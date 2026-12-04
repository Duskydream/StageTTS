"""虚拟舞台资产管理服务：Live2D .zip 安全导入、2D 立绘包、媒体上传与舞台模板库。"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import stat
import tempfile
import threading
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Dict, List, Literal, Optional, Tuple

from backend import config
from backend.schemas import (
    ActorLayer,
    BackdropLayer,
    BadgeHudConfig,
    HudLayer,
    LayerTransform,
    LightingLayer,
    MediaScreenLayer,
    NameplateHudConfig,
    PropLayer,
    SpriteEmotionFrames,
    SpritePackConfig,
    StageAssetDeleteResponse,
    StageAssetsResponse,
    StageCameraPreset,
    StageConfig,
    StageLive2DAsset,
    StageMediaAsset,
    StagePreset,
    StagePresetCreateRequest,
    StagePresetDeleteResponse,
    StageSpritePackAsset,
    SubtitleHudConfig,
    VisualizerHudConfig,
)

_LOCK = threading.Lock()
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")
_SLUG_INVALID_RE = re.compile(r"[^a-zA-Z0-9_-]+")

MAX_LIVE2D_ZIP_BYTES = 200 * 1024 * 1024
MAX_LIVE2D_UNCOMPRESSED_BYTES = 350 * 1024 * 1024
MAX_LIVE2D_FILE_COUNT = 2000
MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_VIDEO_BYTES = 150 * 1024 * 1024

ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"}
ALLOWED_SPRITE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
ALLOWED_VIDEO_EXTS = {".mp4", ".webm", ".mov"}
VALID_SPRITE_SLOTS = {"idle_closed", "idle_open", "blink_closed", "blink_open"}

_BUILTIN_PROP_DEFS: Tuple[Tuple[str, str, str], ...] = (
    ("builtin_podcast_desk", "播客长桌", "podcast_desk.svg"),
    ("builtin_studio_mic", "电容麦克风", "studio_mic.svg"),
    ("builtin_explainer_podium", "演播讲台", "explainer_podium.svg"),
    ("builtin_neon_frame", "演播装饰灯框", "neon_frame.svg"),
)
_BUILTIN_PROP_IDS = {item[0] for item in _BUILTIN_PROP_DEFS}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_safe_id(value: str, label: str = "资产 ID") -> str:
    if not _SAFE_ID_RE.match(value):
        raise ValueError(f"非法{label}: {value}")
    return value


def _make_slug(raw: str, fallback: str) -> str:
    stem = Path(raw).stem if raw else ""
    cleaned = _SLUG_INVALID_RE.sub("_", stem).strip("_-")[:40]
    base = cleaned or fallback
    return f"{base}_{uuid.uuid4().hex[:6]}"


def _models_root() -> Path:
    return config.ASSETS_DIR / "models"


def _sprites_root() -> Path:
    return config.ASSETS_DIR / "stage_assets" / "sprites"


def _global_media_root() -> Path:
    return config.ASSETS_DIR / "stage_assets" / "media"


def _presets_root() -> Path:
    return config.ASSETS_DIR / "stage_presets"


def _project_media_root(project_id: str) -> Path:
    _validate_safe_id(project_id, "项目 ID")
    return config.WORKSPACE_DIR / project_id / "stage_assets"


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _check_image_magic(ext: str, data: bytes) -> bool:
    if len(data) < 4:
        return False
    if ext == ".png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")
    if ext in {".jpg", ".jpeg"}:
        return data.startswith(b"\xff\xd8\xff")
    if ext == ".gif":
        return data.startswith((b"GIF87a", b"GIF89a"))
    if ext == ".webp":
        return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    if ext == ".svg":
        head = data[:512].decode("utf-8", errors="ignore").lstrip()
        return "<svg" in head.lower() or head.startswith("<?xml")
    return False


# ---------------------------------------------------------------------------
# Live2D 模型扫描与 .zip 安全上传
# ---------------------------------------------------------------------------


def _inspect_live2d_folder(folder: Path) -> Optional[StageLive2DAsset]:
    entries = sorted(folder.glob("*.model3.json")) or sorted(folder.glob("*.model.json"))
    if not entries:
        return None
    entry = entries[0]
    total_bytes = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    expressions: List[str] = []
    motion_groups: List[str] = []
    try:
        meta = json.loads(entry.read_text(encoding="utf-8"))
        file_refs = meta.get("FileReferences") if isinstance(meta, dict) else None
        if isinstance(file_refs, dict):
            raw_exps = file_refs.get("Expressions")
            if isinstance(raw_exps, list):
                expressions = [
                    str(item.get("Name"))
                    for item in raw_exps
                    if isinstance(item, dict) and item.get("Name")
                ]
            raw_motions = file_refs.get("Motions")
            if isinstance(raw_motions, dict):
                motion_groups = [str(k) for k in raw_motions.keys() if k]
    except (OSError, json.JSONDecodeError, ValueError):
        pass

    label = folder.name
    meta_file = folder / ".stagetts_meta.json"
    if meta_file.is_file():
        try:
            custom = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(custom, dict) and custom.get("label"):
                label = str(custom["label"])
        except (OSError, json.JSONDecodeError):
            pass

    return StageLive2DAsset(
        id=folder.name,
        label=label,
        url=f"/assets/models/{folder.name}/{entry.name}",
        format="cubism4" if entry.name.endswith(".model3.json") else "cubism2",
        size_mb=round(total_bytes / (1024 * 1024), 2),
        expressions=expressions,
        motion_groups=motion_groups,
    )


def list_live2d_assets() -> List[StageLive2DAsset]:
    """扫描 assets/models 下的所有 Live2D 模型。"""
    root = _models_root()
    if not root.is_dir():
        return []
    assets: List[StageLive2DAsset] = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        item = _inspect_live2d_folder(folder)
        if item is not None:
            assets.append(item)
    return assets


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    mode = info.external_attr >> 16
    return stat.S_ISLNK(mode)


def _validate_zip_member_path(raw_name: str) -> Optional[PurePosixPath]:
    normalized = raw_name.replace("\\", "/")
    if not normalized or normalized.startswith("/") or re.match(r"^[a-zA-Z]:", normalized):
        raise ValueError(f"压缩包包含非法绝对路径: {raw_name}")
    posix = PurePosixPath(normalized)
    parts = posix.parts
    if any(part in {"..", ""} for part in parts):
        raise ValueError(f"压缩包包含越界相对路径（Zip-Slip 拦截）: {raw_name}")
    if any(part == "__MACOSX" or part == ".DS_Store" for part in parts):
        return None
    return posix


def import_live2d_zip(
    filename: str,
    raw_bytes: bytes,
    label: Optional[str] = None,
) -> StageLive2DAsset:
    """安全校验并解压用户上传的 Live2D .zip 压缩包到 assets/models/<model_id>/。"""
    if not raw_bytes:
        raise ValueError("上传的 Live2D 压缩包为空")
    if len(raw_bytes) > MAX_LIVE2D_ZIP_BYTES:
        raise ValueError(f"Live2D 压缩包体积超出上限（最大 {MAX_LIVE2D_ZIP_BYTES // (1024 * 1024)} MB）")

    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
    except zipfile.BadZipFile as exc:
        raise ValueError("上传的文件不是有效的 .zip 压缩包") from exc

    with zf:
        valid_entries: List[Tuple[zipfile.ZipInfo, PurePosixPath]] = []
        declared_uncompressed = 0
        for info in zf.infolist():
            if _is_zip_symlink(info):
                raise ValueError(f"安全限制：压缩包内禁止包含符号链接 ({info.filename})")
            if info.is_dir():
                _validate_zip_member_path(info.filename)
                continue
            member_path = _validate_zip_member_path(info.filename)
            if member_path is None:
                continue
            declared_uncompressed += max(0, info.file_size)
            valid_entries.append((info, member_path))
            if len(valid_entries) > MAX_LIVE2D_FILE_COUNT:
                raise ValueError(f"压缩包文件数量超出上限（最大 {MAX_LIVE2D_FILE_COUNT} 个）")
            if declared_uncompressed > MAX_LIVE2D_UNCOMPRESSED_BYTES:
                raise ValueError(
                    f"压缩包解压后体积超出上限（最大 {MAX_LIVE2D_UNCOMPRESSED_BYTES // (1024 * 1024)} MB）"
                )

        model_entries = [
            (info, p)
            for info, p in valid_entries
            if p.name.endswith(".model3.json") or p.name.endswith(".model.json")
        ]
        if not model_entries:
            raise ValueError("压缩包中未找到 .model3.json 或 .model.json 入口文件")

        # 优先选择层级最浅的 .model3.json
        model_entries.sort(
            key=lambda pair: (0 if pair[1].name.endswith(".model3.json") else 1, len(pair[1].parts), str(pair[1]))
        )
        primary_model_path = model_entries[0][1]
        model_root = primary_model_path.parent

        root = _models_root()
        root.mkdir(parents=True, exist_ok=True)
        model_id = _make_slug(label or primary_model_path.stem.replace(".model3", "").replace(".model", "") or filename, "live2d")
        target_dir = root / model_id
        tmp_dir = Path(tempfile.mkdtemp(prefix=".live2d_upload_", dir=str(root)))

        try:
            tmp_resolved = tmp_dir.resolve()
            extracted_bytes = 0
            for info, member_path in valid_entries:
                try:
                    rel = member_path.relative_to(model_root) if str(model_root) != "." else member_path
                except ValueError:
                    continue
                if not rel.parts:
                    continue
                dest = (tmp_resolved / Path(*rel.parts)).resolve()
                if dest != tmp_resolved and tmp_resolved not in dest.parents:
                    raise ValueError(f"解压路径越界拦截: {info.filename}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, dest.open("wb") as dst:
                    while True:
                        chunk = src.read(65536)
                        if not chunk:
                            break
                        extracted_bytes += len(chunk)
                        if extracted_bytes > MAX_LIVE2D_UNCOMPRESSED_BYTES:
                            raise ValueError("压缩包实际解压体积超出安全上限")
                        dst.write(chunk)

            display_label = (label or "").strip() or primary_model_path.name.replace(".model3.json", "").replace(".model.json", "")
            _atomic_write_json(
                tmp_dir / ".stagetts_meta.json",
                {"label": display_label, "created_at": _now_iso()},
            )

            with _LOCK:
                if target_dir.exists():
                    shutil.rmtree(target_dir, ignore_errors=True)
                os.replace(tmp_dir, target_dir)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    asset = _inspect_live2d_folder(target_dir)
    if asset is None:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise ValueError("解压完成后未检测到有效的 Live2D 模型入口文件")
    return asset


# ---------------------------------------------------------------------------
# 2D 立绘 / PNGTuber 包上传与管理
# ---------------------------------------------------------------------------


def create_sprite_pack(
    *,
    label: str,
    slots: Dict[str, Tuple[str, bytes]],
    talk_bounce: float = 0.015,
    mouth_threshold: float = 0.12,
) -> StageSpritePackAsset:
    """将用户上传的 1 张或多状态 2D 立绘 PNG 打包保存到 assets/stage_assets/sprites/<pack_id>/。"""
    clean_label = (label or "").strip()
    if not clean_label:
        raise ValueError("立绘名称不能为空")
    if not slots:
        raise ValueError("至少需要上传 1 张基础立绘图片（idle_closed）")

    parsed: Dict[str, Dict[str, Tuple[str, bytes]]] = {}
    for raw_key, (fname, data) in slots.items():
        if not data:
            continue
        ext = Path(fname or "sprite.png").suffix.lower()
        if ext not in ALLOWED_SPRITE_EXTS:
            raise ValueError(f"不支持的立绘格式: {ext or '无后缀'}（支持 PNG/WebP/JPG/GIF）")
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError(f"立绘文件 {fname} 超出 {MAX_IMAGE_BYTES // (1024 * 1024)} MB 上限")
        if not _check_image_magic(ext, data):
            raise ValueError(f"立绘文件 {fname} 图像内容校验失败")

        if ":" in raw_key:
            emotion, slot_name = raw_key.split(":", 1)
        else:
            emotion, slot_name = "neutral", raw_key
        emotion = emotion.strip().lower() or "neutral"
        slot_name = slot_name.strip().lower()
        if slot_name not in VALID_SPRITE_SLOTS:
            raise ValueError(f"非法的立绘状态槽位: {slot_name}")
        parsed.setdefault(emotion, {})[slot_name] = (ext, data)

    if not parsed:
        raise ValueError("未收到有效的立绘图像文件")

    # 确保存在 neutral 情绪及每个情绪都有 idle_closed
    if "neutral" not in parsed:
        first_emotion = next(iter(parsed))
        parsed["neutral"] = dict(parsed[first_emotion])
    for emotion, frame_map in list(parsed.items()):
        if "idle_closed" not in frame_map:
            fallback = next(iter(frame_map.values()))
            frame_map["idle_closed"] = fallback

    pack_id = _make_slug(clean_label, "sprite")
    pack_dir = _sprites_root() / pack_id
    pack_dir.mkdir(parents=True, exist_ok=True)

    emotions_cfg: Dict[str, SpriteEmotionFrames] = {}
    total_bytes = 0
    try:
        for emotion, frame_map in parsed.items():
            safe_emotion = _SLUG_INVALID_RE.sub("_", emotion).strip("_") or "neutral"
            urls: Dict[str, str] = {}
            for slot_name, (ext, data) in frame_map.items():
                out_name = f"{safe_emotion}_{slot_name}{ext}"
                out_path = pack_dir / out_name
                out_path.write_bytes(data)
                total_bytes += len(data)
                urls[slot_name] = f"/assets/stage_assets/sprites/{pack_id}/{out_name}"
            emotions_cfg[safe_emotion] = SpriteEmotionFrames(
                idle_closed=urls["idle_closed"],
                idle_open=urls.get("idle_open"),
                blink_closed=urls.get("blink_closed"),
                blink_open=urls.get("blink_open"),
            )

        sprite_pack = SpritePackConfig(
            pack_id=pack_id,
            emotions=emotions_cfg,
            talk_bounce=talk_bounce,
            mouth_threshold=mouth_threshold,
        )
        preview_url = emotions_cfg["neutral"].idle_closed
        asset = StageSpritePackAsset(
            id=pack_id,
            label=clean_label,
            preview_url=preview_url,
            sprite_pack=sprite_pack,
            size_mb=round(total_bytes / (1024 * 1024), 2),
            created_at=_now_iso(),
        )
        _atomic_write_json(pack_dir / "pack.json", asset.model_dump(mode="json"))
        return asset
    except Exception:
        shutil.rmtree(pack_dir, ignore_errors=True)
        raise


def list_sprite_packs() -> List[StageSpritePackAsset]:
    """列出全部已上传的 2D 立绘 / PNGTuber 包。"""
    root = _sprites_root()
    if not root.is_dir():
        return []
    items: List[StageSpritePackAsset] = []
    for folder in sorted(root.iterdir()):
        pack_file = folder / "pack.json"
        if not folder.is_dir() or not pack_file.is_file():
            continue
        try:
            items.append(StageSpritePackAsset.model_validate_json(pack_file.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    items.sort(key=lambda item: item.created_at, reverse=True)
    return items


# ---------------------------------------------------------------------------
# 背景 / 道具 / 台标 / 大屏媒体上传与内置道具
# ---------------------------------------------------------------------------


def _load_media_index(index_path: Path) -> List[StageMediaAsset]:
    if not index_path.is_file():
        return []
    try:
        raw = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(raw, list):
        return []
    items: List[StageMediaAsset] = []
    for entry in raw:
        try:
            items.append(StageMediaAsset.model_validate(entry))
        except ValueError:
            continue
    return items


def upload_stage_media(
    *,
    filename: str,
    raw_bytes: bytes,
    scope: Literal["global", "project"] = "global",
    category: Literal["backdrop", "prop", "screen", "logo"] = "prop",
    project_id: Optional[str] = None,
    label: Optional[str] = None,
) -> StageMediaAsset:
    """上传背景图/道具/台标/演播大屏素材（图片或短视频）。"""
    if not raw_bytes:
        raise ValueError("上传的媒体文件为空")
    ext = Path(filename or "").suffix.lower()
    if ext in ALLOWED_IMAGE_EXTS:
        kind: Literal["image", "video"] = "image"
        if len(raw_bytes) > MAX_IMAGE_BYTES:
            raise ValueError(f"图片文件大小超过 {MAX_IMAGE_BYTES // (1024 * 1024)} MB 上限")
        if not _check_image_magic(ext, raw_bytes):
            raise ValueError(f"图片文件 {filename} 格式校验失败")
    elif ext in ALLOWED_VIDEO_EXTS:
        kind = "video"
        if len(raw_bytes) > MAX_VIDEO_BYTES:
            raise ValueError(f"视频文件大小超过 {MAX_VIDEO_BYTES // (1024 * 1024)} MB 上限")
    else:
        raise ValueError(
            f"不支持的媒体格式: {ext or '无后缀'}（支持 PNG/JPG/WebP/GIF/SVG/MP4/WebM/MOV）"
        )

    asset_id = _make_slug(label or filename, category)
    stored_name = f"{asset_id}{ext}"

    if scope == "project":
        if not project_id:
            raise ValueError("项目级素材上传必须提供 project_id")
        target_dir = _project_media_root(project_id)
        url = f"/workspace/{project_id}/stage_assets/{stored_name}"
    else:
        target_dir = _global_media_root()
        url = f"/assets/stage_assets/media/{stored_name}"

    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / stored_name
    out_path.write_bytes(raw_bytes)

    asset = StageMediaAsset(
        id=asset_id,
        label=(label or "").strip() or Path(filename).stem or asset_id,
        url=url,
        kind=kind,
        category=category,
        scope=scope,
        size_mb=round(len(raw_bytes) / (1024 * 1024), 2),
        builtin=False,
        created_at=_now_iso(),
    )

    with _LOCK:
        index_path = target_dir / "index.json"
        entries = [item for item in _load_media_index(index_path) if item.id != asset.id]
        entries.insert(0, asset)
        _atomic_write_json(index_path, [item.model_dump(mode="json") for item in entries])

    return asset


def list_stage_media(project_id: Optional[str] = None) -> List[StageMediaAsset]:
    """列出全局媒体资产及指定项目的私有媒体资产。"""
    results: List[StageMediaAsset] = []
    global_dir = _global_media_root()
    for item in _load_media_index(global_dir / "index.json"):
        try:
            if config.resolve_media_path(item.url).is_file():
                results.append(item)
        except ValueError:
            continue

    if project_id:
        proj_dir = _project_media_root(project_id)
        for item in _load_media_index(proj_dir / "index.json"):
            try:
                if config.resolve_media_path(item.url).is_file():
                    results.append(item)
            except ValueError:
                continue

    results.sort(key=lambda item: item.created_at, reverse=True)
    return results


def list_builtin_props() -> List[StageMediaAsset]:
    """列出随仓库内置的轻量演播室 SVG 道具。"""
    primary_dir = config.ASSETS_DIR / "stage_assets" / "builtin"
    fallback_dir = config.ROOT_DIR / "assets" / "stage_assets" / "builtin"
    builtin_dir = primary_dir if primary_dir.is_dir() else fallback_dir
    props: List[StageMediaAsset] = []
    for prop_id, label, filename in _BUILTIN_PROP_DEFS:
        file_path = builtin_dir / filename
        size_mb = round(file_path.stat().st_size / (1024 * 1024), 4) if file_path.is_file() else 0.0
        props.append(
            StageMediaAsset(
                id=prop_id,
                label=label,
                url=f"/assets/stage_assets/builtin/{filename}",
                kind="builtin_svg",
                category="prop",
                scope="builtin",
                size_mb=size_mb,
                builtin=True,
                created_at="",
            )
        )
    return props


def list_all_stage_assets(project_id: Optional[str] = None) -> StageAssetsResponse:
    """汇总返回 Live2D、2D 立绘包、上传媒体和内置 SVG 道具。"""
    return StageAssetsResponse(
        live2d=list_live2d_assets(),
        sprites=list_sprite_packs(),
        media=list_stage_media(project_id=project_id),
        builtin_props=list_builtin_props(),
    )


def delete_stage_asset(
    kind: str,
    asset_id: str,
    project_id: Optional[str] = None,
) -> StageAssetDeleteResponse:
    """删除用户上传的舞台资产，禁止删除内置资产。"""
    _validate_safe_id(asset_id, "资产 ID")
    if kind == "builtin" or asset_id in _BUILTIN_PROP_IDS:
        raise ValueError("内置演播室道具不可删除")

    if kind == "live2d":
        root = _models_root().resolve()
        target = (root / asset_id).resolve()
        if target == root or root not in target.parents or not target.is_dir():
            raise FileNotFoundError(f"未找到 Live2D 模型: {asset_id}")
        shutil.rmtree(target)
        return StageAssetDeleteResponse(deleted_kind="live2d", deleted_id=asset_id)

    if kind == "sprite":
        root = _sprites_root().resolve()
        target = (root / asset_id).resolve()
        if target == root or root not in target.parents or not target.is_dir():
            raise FileNotFoundError(f"未找到 2D 立绘包: {asset_id}")
        shutil.rmtree(target)
        return StageAssetDeleteResponse(deleted_kind="sprite", deleted_id=asset_id)

    if kind == "media":
        search_dirs: List[Path] = [_global_media_root()]
        if project_id:
            search_dirs.insert(0, _project_media_root(project_id))
        with _LOCK:
            for directory in search_dirs:
                index_path = directory / "index.json"
                entries = _load_media_index(index_path)
                match = next((item for item in entries if item.id == asset_id), None)
                if match is None:
                    continue
                if match.builtin:
                    raise ValueError("内置资产不可删除")
                remaining = [item for item in entries if item.id != asset_id]
                _atomic_write_json(index_path, [item.model_dump(mode="json") for item in remaining])
                try:
                    file_path = config.resolve_media_path(match.url)
                    if file_path.is_file() and directory.resolve() in file_path.resolve().parents:
                        file_path.unlink(missing_ok=True)
                except ValueError:
                    pass
                return StageAssetDeleteResponse(deleted_kind="media", deleted_id=asset_id)
        raise FileNotFoundError(f"未找到媒体资产: {asset_id}")

    raise ValueError(f"不支持的资产类别: {kind}")


# ---------------------------------------------------------------------------
# 4 套内置舞台模板与跨项目自定义模板库
# ---------------------------------------------------------------------------


def _build_podcast_duo_template() -> StagePreset:
    stage = StageConfig(
        template_id="podcast_duo",
        aspect_ratio="16:9",
        width=1920,
        height=1080,
        active_camera_id="wide",
        auto_focus_speaker=True,
        auto_focus_zoom=1.18,
        default_transition_sec=0.45,
        cameras=[
            StageCameraPreset(id="wide", label="全景双人", x=0.5, y=0.5, zoom=1.0),
            StageCameraPreset(id="focus_slot_1", label="特写 左侧角色", x=0.32, y=0.48, zoom=1.28),
            StageCameraPreset(id="focus_slot_2", label="特写 右侧角色", x=0.68, y=0.48, zoom=1.28),
        ],
        layers=[
            BackdropLayer(
                id="bg_main",
                name="播客暖暗背景",
                kind="gradient",
                color="#171514",
                gradient_end="#0b0b0c",
                gradient_angle=165.0,
                vignette=0.42,
                transform=LayerTransform(x=0.5, y=0.5, scale=1.0, parallax=0.05),
            ),
            LightingLayer(
                id="light_main",
                name="演播追光灯",
                ambient_tint="#ffe8cc",
                ambient_strength=0.06,
                spotlight_enabled=True,
                spotlight_follow_speaker=True,
                spotlight_x=0.5,
                spotlight_y=0.35,
                spotlight_radius=0.56,
                spotlight_intensity=0.26,
                spotlight_color="#fff3de",
                particles="dust",
                particle_density=0.28,
                transform=LayerTransform(x=0.5, y=0.5, scale=1.0, parallax=0.08),
            ),
            ActorLayer(
                id="actor_slot_1",
                name="主持人 A",
                speaker="SLOT_1",
                speaking_scale_boost=1.05,
                idle_dim=0.72,
                idle_breath=True,
                show_shadow=True,
                transform=LayerTransform(x=0.30, y=0.58, scale=0.88, parallax=0.18),
            ),
            ActorLayer(
                id="actor_slot_2",
                name="嘉宾 B",
                speaker="SLOT_2",
                speaking_scale_boost=1.05,
                idle_dim=0.72,
                idle_breath=True,
                show_shadow=True,
                transform=LayerTransform(x=0.70, y=0.58, scale=0.88, flip_x=True, parallax=0.18),
            ),
            PropLayer(
                id="prop_desk",
                name="播客长桌",
                asset_url="/assets/stage_assets/builtin/podcast_desk.svg",
                kind="builtin_svg",
                transform=LayerTransform(x=0.5, y=0.89, scale=1.0, width=0.92, height=0.24, parallax=0.28),
            ),
            PropLayer(
                id="prop_mic_left",
                name="左侧电容麦",
                asset_url="/assets/stage_assets/builtin/studio_mic.svg",
                kind="builtin_svg",
                transform=LayerTransform(x=0.37, y=0.75, scale=1.0, width=0.085, height=0.20, parallax=0.3),
            ),
            PropLayer(
                id="prop_mic_right",
                name="右侧电容麦",
                asset_url="/assets/stage_assets/builtin/studio_mic.svg",
                kind="builtin_svg",
                transform=LayerTransform(x=0.63, y=0.75, scale=1.0, width=0.085, height=0.20, flip_x=True, parallax=0.3),
            ),
            HudLayer(
                id="hud_main",
                name="字幕与播客 HUD",
                subtitle=SubtitleHudConfig(enabled=True, y=0.87, font_size=36),
                nameplate=NameplateHudConfig(enabled=True, style="broadcast_bar", placement="auto_actor"),
                visualizer=VisualizerHudConfig(enabled=True, style="bars", x=0.5, y=0.96, width=0.34, height=0.045),
                badge=BadgeHudConfig(show_ai_compliance=True, ai_badge_position="top_right"),
            ),
        ],
    )
    return StagePreset(
        preset_id="podcast_duo",
        name="双人播客演播室",
        description="双角色左右对坐、前景播客桌与双电容麦、自动跟焦与 16 频段频谱条。",
        builtin=True,
        created_at="2026-01-01T00:00:00+00:00",
        stage=stage,
    )


def _build_podcast_roundtable_template() -> StagePreset:
    stage = StageConfig(
        template_id="podcast_roundtable",
        aspect_ratio="16:9",
        width=1920,
        height=1080,
        active_camera_id="wide",
        auto_focus_speaker=True,
        auto_focus_zoom=1.2,
        default_transition_sec=0.45,
        cameras=[
            StageCameraPreset(id="wide", label="全景圆桌", x=0.5, y=0.5, zoom=1.0),
            StageCameraPreset(id="focus_slot_1", label="特写 角色 1", x=0.25, y=0.48, zoom=1.26),
            StageCameraPreset(id="focus_slot_2", label="特写 角色 2", x=0.50, y=0.48, zoom=1.26),
            StageCameraPreset(id="focus_slot_3", label="特写 角色 3", x=0.75, y=0.48, zoom=1.26),
        ],
        layers=[
            BackdropLayer(
                id="bg_main",
                name="圆桌演播背景",
                kind="gradient",
                color="#14161a",
                gradient_end="#090a0d",
                gradient_angle=180.0,
                vignette=0.38,
                transform=LayerTransform(x=0.5, y=0.5, scale=1.0, parallax=0.05),
            ),
            LightingLayer(
                id="light_main",
                name="演播追光与微尘",
                spotlight_enabled=True,
                spotlight_follow_speaker=True,
                spotlight_intensity=0.24,
                particles="dust",
                particle_density=0.35,
                transform=LayerTransform(x=0.5, y=0.5, scale=1.0, parallax=0.08),
            ),
            ActorLayer(
                id="actor_slot_1",
                name="圆桌角色 1",
                speaker="SLOT_1",
                speaking_scale_boost=1.05,
                idle_dim=0.72,
                transform=LayerTransform(x=0.22, y=0.60, scale=0.80, parallax=0.18),
            ),
            ActorLayer(
                id="actor_slot_2",
                name="圆桌角色 2",
                speaker="SLOT_2",
                speaking_scale_boost=1.05,
                idle_dim=0.72,
                transform=LayerTransform(x=0.50, y=0.58, scale=0.84, parallax=0.20),
            ),
            ActorLayer(
                id="actor_slot_3",
                name="圆桌角色 3",
                speaker="SLOT_3",
                speaking_scale_boost=1.05,
                idle_dim=0.72,
                transform=LayerTransform(x=0.78, y=0.60, scale=0.80, flip_x=True, parallax=0.18),
            ),
            HudLayer(
                id="hud_main",
                name="圆桌字幕 HUD",
                subtitle=SubtitleHudConfig(enabled=True, y=0.89, font_size=36),
                nameplate=NameplateHudConfig(enabled=True, style="pill_tag", placement="auto_actor"),
                visualizer=VisualizerHudConfig(enabled=False),
                badge=BadgeHudConfig(show_ai_compliance=True, ai_badge_position="top_right"),
            ),
        ],
    )
    return StagePreset(
        preset_id="podcast_roundtable",
        name="多人圆桌对话",
        description="按项目角色数自动均分 2–4 个站位，说话高亮放大、倾听柔和压暗。",
        builtin=True,
        created_at="2026-01-01T00:00:00+00:00",
        stage=stage,
    )


def _build_explainer_screen_template() -> StagePreset:
    stage = StageConfig(
        template_id="explainer_screen",
        aspect_ratio="16:9",
        width=1920,
        height=1080,
        active_camera_id="wide",
        auto_focus_speaker=False,
        auto_focus_zoom=1.15,
        default_transition_sec=0.5,
        cameras=[
            StageCameraPreset(id="wide", label="全景讲解", x=0.5, y=0.5, zoom=1.0),
            StageCameraPreset(id="focus_screen", label="特写 演播大屏", x=0.36, y=0.45, zoom=1.42),
            StageCameraPreset(id="focus_host", label="特写 主播", x=0.80, y=0.54, zoom=1.45),
        ],
        layers=[
            BackdropLayer(
                id="bg_main",
                name="深灰演播背景",
                kind="gradient",
                color="#141416",
                gradient_end="#0b0b0d",
                gradient_angle=135.0,
                vignette=0.35,
                transform=LayerTransform(x=0.5, y=0.5, scale=1.0, parallax=0.04),
            ),
            MediaScreenLayer(
                id="screen_main",
                name="演播大屏",
                source_mode="source_video",
                fit="contain",
                frame_style="monitor",
                border_radius=10.0,
                border_color="#383838",
                border_width=2.0,
                shadow=True,
                transition="fade",
                transform=LayerTransform(x=0.36, y=0.44, scale=1.0, width=0.64, height=0.66, parallax=0.12),
            ),
            LightingLayer(
                id="light_main",
                name="讲解聚光",
                spotlight_enabled=True,
                spotlight_follow_speaker=False,
                spotlight_x=0.80,
                spotlight_y=0.38,
                spotlight_radius=0.45,
                spotlight_intensity=0.22,
                transform=LayerTransform(x=0.5, y=0.5, scale=1.0, parallax=0.06),
            ),
            ActorLayer(
                id="actor_slot_1",
                name="主讲人",
                speaker="SLOT_1",
                speaking_scale_boost=1.03,
                idle_dim=0.85,
                idle_breath=True,
                transform=LayerTransform(x=0.82, y=0.58, scale=0.84, parallax=0.20),
            ),
            PropLayer(
                id="prop_podium",
                name="演播讲台",
                asset_url="/assets/stage_assets/builtin/explainer_podium.svg",
                kind="builtin_svg",
                transform=LayerTransform(x=0.82, y=0.89, scale=1.0, width=0.28, height=0.24, parallax=0.26),
            ),
            HudLayer(
                id="hud_main",
                name="科普字幕 HUD",
                subtitle=SubtitleHudConfig(enabled=True, y=0.89, font_size=36, max_width=0.76),
                nameplate=NameplateHudConfig(enabled=True, style="minimal", placement="bottom_left", x=0.04, y=0.83),
                visualizer=VisualizerHudConfig(enabled=False),
                badge=BadgeHudConfig(show_ai_compliance=True, ai_badge_position="top_right"),
            ),
        ],
    )
    return StagePreset(
        preset_id="explainer_screen",
        name="单人科普 / 画面讲解",
        description="左侧 64% 演播大屏（支持原视频同步或多图/视频切页）+ 右侧主播与极简讲台。",
        builtin=True,
        created_at="2026-01-01T00:00:00+00:00",
        stage=stage,
    )


def _build_chroma_studio_template() -> StagePreset:
    stage = StageConfig(
        template_id="chroma_studio",
        aspect_ratio="16:9",
        width=1920,
        height=1080,
        active_camera_id="wide",
        auto_focus_speaker=False,
        default_transition_sec=0.4,
        cameras=[
            StageCameraPreset(id="wide", label="标准半身", x=0.5, y=0.5, zoom=1.0),
            StageCameraPreset(id="closeup", label="近景特写", x=0.5, y=0.42, zoom=1.35),
        ],
        layers=[
            BackdropLayer(
                id="bg_chroma",
                name="标准绿幕背景",
                kind="chroma_key",
                color="#00B140",
                gradient_end="#00B140",
                vignette=0.0,
                transform=LayerTransform(x=0.5, y=0.5, scale=1.0, parallax=0.0),
            ),
            ActorLayer(
                id="actor_slot_1",
                name="居中角色",
                speaker="SLOT_1",
                speaking_scale_boost=1.02,
                idle_dim=1.0,
                show_shadow=False,
                transform=LayerTransform(x=0.5, y=0.56, scale=0.95, parallax=0.1),
            ),
            HudLayer(
                id="hud_main",
                name="绿幕 HUD（默认精简）",
                subtitle=SubtitleHudConfig(enabled=False),
                nameplate=NameplateHudConfig(enabled=False),
                visualizer=VisualizerHudConfig(enabled=False),
                badge=BadgeHudConfig(show_ai_compliance=True, ai_badge_position="top_right"),
            ),
        ],
    )
    return StagePreset(
        preset_id="chroma_studio",
        name="纯净抠像演播间",
        description="#00B140 标准绿幕背景与居中单人角色，适合二次剪辑或 OBS 色键抠像。",
        builtin=True,
        created_at="2026-01-01T00:00:00+00:00",
        stage=stage,
    )


def get_builtin_stage_presets() -> List[StagePreset]:
    """返回 4 套内置 2.5D 虚拟舞台模板。"""
    return [
        _build_podcast_duo_template(),
        _build_podcast_roundtable_template(),
        _build_explainer_screen_template(),
        _build_chroma_studio_template(),
    ]


_BUILTIN_PRESET_IDS = {"podcast_duo", "podcast_roundtable", "explainer_screen", "chroma_studio"}


def list_stage_presets() -> List[StagePreset]:
    """返回内置舞台模板 + 用户保存的自定义全局模板。"""
    presets = get_builtin_stage_presets()
    root = _presets_root()
    custom: List[StagePreset] = []
    if root.is_dir():
        for path in sorted(root.glob("*.json")):
            try:
                preset = StagePreset.model_validate_json(path.read_text(encoding="utf-8"))
                preset.builtin = False
                custom.append(preset)
            except (OSError, ValueError):
                continue
    custom.sort(key=lambda item: item.created_at, reverse=True)
    return presets + custom


def create_stage_preset(req: StagePresetCreateRequest) -> StagePreset:
    """将当前项目舞台配置另存为全局可复用模板。"""
    clean_name = req.name.strip()
    if not clean_name:
        raise ValueError("舞台模板名称不能为空")

    stage_copy = req.stage.model_copy(deep=True)
    if req.detach_speakers:
        slot_index = 1
        for layer in stage_copy.layers:
            if isinstance(layer, ActorLayer):
                layer.speaker = f"SLOT_{slot_index}"
                slot_index += 1

    preset_id = _make_slug(clean_name, "preset")
    stage_copy.template_id = preset_id
    preset = StagePreset(
        preset_id=preset_id,
        name=clean_name,
        description=req.description.strip(),
        builtin=False,
        created_at=_now_iso(),
        stage=stage_copy,
    )
    out_path = _presets_root() / f"{preset_id}.json"
    with _LOCK:
        _atomic_write_json(out_path, preset.model_dump(mode="json"))
    return preset


def delete_stage_preset(preset_id: str) -> StagePresetDeleteResponse:
    """删除用户自定义舞台模板（禁止删除内置模板）。"""
    _validate_safe_id(preset_id, "模板 ID")
    if preset_id in _BUILTIN_PRESET_IDS:
        raise ValueError("内置舞台模板不可删除")
    root = _presets_root().resolve()
    target = (root / f"{preset_id}.json").resolve()
    if target == root or root not in target.parents or not target.is_file():
        raise FileNotFoundError(f"未找到自定义舞台模板: {preset_id}")
    with _LOCK:
        target.unlink()
    return StagePresetDeleteResponse(deleted_id=preset_id)


def aspect_dimensions(aspect_ratio: str) -> Tuple[int, int]:
    """根据画幅比例返回标准逻辑分辨率。"""
    if aspect_ratio == "9:16":
        return 1080, 1920
    if aspect_ratio == "1:1":
        return 1080, 1080
    return 1920, 1080


def _collect_script_speakers(script: object) -> List[str]:
    ordered: List[str] = []
    seen: set[str] = set()
    for seg in getattr(script, "segments", []) or []:
        spk = getattr(seg, "speaker", "")
        if spk and spk != "UNKNOWN" and spk not in seen:
            seen.add(spk)
            ordered.append(spk)
    characters = getattr(script, "characters", {}) or {}
    for key in characters:
        if key != "UNKNOWN" and key not in seen:
            seen.add(key)
            ordered.append(key)
    if not ordered and characters:
        ordered.append(next(iter(characters)))
    return ordered or ["S01"]


def instantiate_stage_template_for_script(
    template_stage: StageConfig,
    script: object,
    aspect_ratio: Optional[str] = None,
) -> StageConfig:
    """将通用舞台模板绑定到项目实际角色与媒体模式，与前端 stageTemplates 行为一致。"""
    stage = template_stage.model_copy(deep=True)
    if aspect_ratio in {"16:9", "9:16", "1:1"}:
        w, h = aspect_dimensions(aspect_ratio)
        stage.aspect_ratio = aspect_ratio  # type: ignore[assignment]
        stage.width = w
        stage.height = h

    speakers = _collect_script_speakers(script)
    characters = getattr(script, "characters", {}) or {}
    has_source_video = bool(getattr(getattr(script, "media", None), "source_video", None))

    def _display_name(spk: str) -> str:
        cfg = characters.get(spk)
        return str(getattr(cfg, "display_name", "") or spk)

    if stage.template_id == "podcast_roundtable":
        count = min(4, max(1, len(speakers)))
        non_actors = [layer for layer in stage.layers if not isinstance(layer, ActorLayer)]
        hud_idx = next((i for i, layer in enumerate(non_actors) if isinstance(layer, HudLayer)), -1)
        actors: List[ActorLayer] = []
        cameras = [StageCameraPreset(id="wide", label="全景圆桌", x=0.5, y=0.5, zoom=1.0)]
        for i in range(count):
            spk = speakers[i]
            x = 0.5 if count == 1 else round(0.18 + (0.64 * i) / (count - 1), 3)
            y = 0.6 if count >= 3 and (i == 0 or i == count - 1) else 0.58
            scale = 0.72 if count >= 4 else (0.8 if count == 3 else 0.86)
            actors.append(
                ActorLayer(
                    id=f"actor_{spk}",
                    name=_display_name(spk),
                    speaker=spk,
                    speaking_scale_boost=1.05,
                    idle_dim=0.72,
                    transform=LayerTransform(
                        x=x,
                        y=y,
                        scale=scale,
                        flip_x=i >= (count + 1) // 2,
                        parallax=0.18 + (i % 2) * 0.02,
                    ),
                )
            )
            cameras.append(
                StageCameraPreset(id=f"focus_{spk}", label=f"特写 {_display_name(spk)}", x=x, y=0.48, zoom=1.28)
            )
        if hud_idx >= 0:
            stage.layers = [*non_actors[:hud_idx], *actors, *non_actors[hud_idx:]]
        else:
            stage.layers = [*non_actors, *actors]
        stage.cameras = cameras
        return stage

    bound_slots: Dict[str, str] = {}
    next_layers = []
    slot_cursor = 0
    for layer in stage.layers:
        if isinstance(layer, ActorLayer):
            match = re.match(r"^SLOT_(\d+)$", layer.speaker, re.IGNORECASE)
            if match:
                slot_idx = max(0, int(match.group(1)) - 1)
                if slot_idx < len(speakers):
                    spk = speakers[slot_idx]
                    bound_slots[layer.speaker.upper()] = spk
                    layer_copy = layer.model_copy(deep=True)
                    layer_copy.id = f"actor_{spk}"
                    layer_copy.name = _display_name(spk)
                    layer_copy.speaker = spk
                    next_layers.append(layer_copy)
                elif slot_idx == 0:
                    spk = speakers[0]
                    bound_slots[layer.speaker.upper()] = spk
                    layer_copy = layer.model_copy(deep=True)
                    layer_copy.id = f"actor_{spk}"
                    layer_copy.name = _display_name(spk)
                    layer_copy.speaker = spk
                    next_layers.append(layer_copy)
                slot_cursor += 1
                continue
            slot_cursor += 1
        elif isinstance(layer, MediaScreenLayer):
            screen_copy = layer.model_copy(deep=True)
            screen_copy.source_mode = "source_video" if has_source_video else "media_list"
            next_layers.append(screen_copy)
            continue
        next_layers.append(layer)

    actor_layers = [layer for layer in next_layers if isinstance(layer, ActorLayer)]
    if stage.template_id == "podcast_duo" and len(actor_layers) == 1:
        actor_layers[0].transform.x = 0.5
        actor_layers[0].transform.y = 0.57
        actor_layers[0].transform.scale = 0.92
        actor_layers[0].transform.flip_x = False

    updated_cameras: List[StageCameraPreset] = []
    for cam in stage.cameras:
        cam_copy = cam.model_copy(deep=True)
        match = re.match(r"^focus_(slot_\d+)$", cam_copy.id, re.IGNORECASE)
        if match:
            spk = bound_slots.get(match.group(1).upper())
            if spk:
                cam_copy.id = f"focus_{spk}"
                cam_copy.label = f"特写 {_display_name(spk)}"
        updated_cameras.append(cam_copy)

    stage.layers = next_layers
    stage.cameras = updated_cameras
    return stage


def ensure_default_stage_for_script(script: object) -> StageConfig:
    """为尚未配置 stage 的项目返回智能默认 StageConfig（不直接落盘）。"""
    existing = getattr(script, "stage", None)
    if isinstance(existing, StageConfig):
        return existing
    speakers = _collect_script_speakers(script)
    if len(speakers) >= 3:
        template_id = "podcast_roundtable"
    elif len(speakers) == 2:
        template_id = "podcast_duo"
    else:
        template_id = "explainer_screen"
    presets = get_builtin_stage_presets()
    preset = next((p for p in presets if p.preset_id == template_id), presets[0])
    return instantiate_stage_template_for_script(preset.stage, script)
