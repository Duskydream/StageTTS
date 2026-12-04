"""Create one project timeline from an ordered set of uploaded videos."""
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from uuid import uuid4

from fastapi import UploadFile

from backend import config
from backend.agent.tools import save_project_script
from backend.schemas import MediaInfo, ProjectScript


def _probe(path: Path) -> dict:
    result = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
                            capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def _normalize(source, destination, duration, has_audio, width, height, fps):
    args = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source)]
    if not has_audio:
        args += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    video = (f"scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
             f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps},"
             "tpad=stop_mode=clone:stop_duration=1,format=yuv420p")
    subprocess.run(args + ["-map", "0:V:0", "-map", "0:a:0" if has_audio else "1:a:0",
                          "-vf", video, "-af", "aresample=48000:async=1:first_pts=0,apad",
                          "-t", str(duration), "-c:v", "libx264", "-preset", "fast", "-threads", "4",
                          "-c:a", "aac", "-ac", "2", "-b:a", "192k", str(destination)],
                   check=True, capture_output=True, text=True)


def import_videos(files: list[UploadFile]) -> dict:
    if len(files) < 2:
        raise ValueError("请至少选择两个视频")
    project_id = f"proj_multi_{uuid4().hex[:12]}"
    destination = config.WORKSPACE_DIR / project_id
    with tempfile.TemporaryDirectory(prefix=".multi-import-", dir=config.WORKSPACE_DIR) as work:
        root = Path(work)
        inputs = root / "sources"
        inputs.mkdir()
        staged = []
        for index, upload in enumerate(files, 1):
            original_name = (upload.filename or f"视频 {index}").replace("\\", "/").split("/")[-1]
            suffix = Path(original_name).suffix.lower()
            if not re.fullmatch(r"\.[a-z0-9]{1,10}", suffix):
                suffix = ".video"
            source = inputs / f"{index:04d}{suffix}"
            with source.open("wb") as target:
                shutil.copyfileobj(upload.file, target)
            try:
                info = _probe(source)
                video = next(stream for stream in info["streams"] if stream["codec_type"] == "video"
                             and not stream.get("disposition", {}).get("attached_pic"))
                duration = float(info["format"]["duration"])
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError
            except (subprocess.CalledProcessError, StopIteration, TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"无法导入第 {index} 个文件「{original_name}」，请选择可播放的视频。") from exc
            staged.append((source, original_name, video, duration,
                           any(stream["codec_type"] == "audio" for stream in info["streams"])))
        first = staged[0][2]
        width = max(2, first["width"] // 2 * 2)
        height = max(2, first["height"] // 2 * 2)
        try:
            rate = Fraction(first.get("avg_frame_rate", "0/1"))
            fps = str(rate) if rate > 0 else "24"
        except (ZeroDivisionError, ValueError):
            fps = "24"
        parts = []
        offsets = []
        offset = 0.0
        for index, (source, name, _, duration, audio) in enumerate(staged, 1):
            part = root / f"part-{index:04d}.mp4"
            try:
                _normalize(source, part, duration, audio, width, height, fps)
                length = float(_probe(part)["format"]["duration"])
            except subprocess.CalledProcessError as exc:
                raise ValueError(f"处理第 {index} 个视频「{name}」失败：{exc.stderr.strip()[-400:]}") from exc
            parts.append(f"file '{part.name}'")
            offsets.append({"index": index, "name": name, "file": source.relative_to(root).as_posix(),
                            "start": round(offset, 6), "end": round(offset + length, 6)})
            offset += length
        assembly = root / "timeline.ffconcat"
        assembly.write_text("\n".join(parts) + "\n", encoding="utf-8")
        combined = root / "input.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "1",
                        "-i", str(assembly), "-map", "0:v", "-map", "0:a", "-c", "copy",
                        "-movflags", "+faststart", str(combined)], check=True, capture_output=True, text=True)
        duration = float(_probe(combined)["format"]["duration"])
        media_url = f"/workspace/{project_id}/input.mp4"
        destination.mkdir()
        try:
            inputs.replace(destination / "sources")
            combined.replace(destination / "input.mp4")
            (destination / "sources.json").write_text(json.dumps(offsets, ensure_ascii=False, indent=2), encoding="utf-8")
            save_project_script(ProjectScript(project_id=project_id, mode="video_dubbing",
                                              parse_backend=config.DEFAULT_VIDEO_PARSE_BACKEND,
                                              media=MediaInfo(source_video=media_url, duration=duration)))
        except BaseException:
            shutil.rmtree(destination)
            raise
    return {"project_id": project_id, "media_url": media_url, "duration": duration}
