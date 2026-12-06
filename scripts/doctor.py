"""Read-only environment & configuration preflight check for StageTTS."""

from __future__ import annotations

import argparse
import importlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED_PACKAGES = (
    ("fastapi", "fastapi"),
    ("starlette", "starlette"),
    ("uvicorn", "uvicorn"),
    ("pydantic", "pydantic"),
    ("pydantic_settings", "pydantic-settings"),
    ("openai", "openai"),
    ("httpx", "httpx"),
    ("pydub", "pydub"),
    ("multipart", "python-multipart"),
    ("dotenv", "python-dotenv"),
    ("yaml", "PyYAML"),
    ("librosa", "librosa"),
    ("psutil", "psutil"),
)


def _check_executable(raw: str) -> bool:
    cmd = (raw or "").strip()
    if not cmd:
        return False
    return Path(cmd).is_file() or shutil.which(cmd) is not None


def run_doctor(*, strict: bool = False) -> int:
    missing_required = 0

    print(f"[INFO] Python: {sys.version.split()[0]} ({sys.executable})")

    # 1. Core Python packages
    for mod_name, pkg_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(mod_name)
            print(f"[OK]   package: {pkg_name}")
        except ImportError:
            missing_required += 1
            print(f"[MISSING] package: {pkg_name}  (pip install {pkg_name})")

    # 2. FFmpeg / FFprobe
    for tool in ("ffmpeg", "ffprobe"):
        path = shutil.which(tool)
        if path:
            print(f"[OK]   tool: {tool} -> {path}")
        else:
            missing_required += 1
            print(f"[MISSING] tool: {tool} (not found on PATH)")

    # 3. backend/.env and config
    env_file = ROOT / "backend" / ".env"
    if env_file.is_file():
        print(f"[OK]   config: {env_file}")
    else:
        print(f"[WARN] config: {env_file} missing (copy backend/.env.example)")

    from backend import config

    for label, path in (
        ("WORKSPACE_DIR", config.WORKSPACE_DIR),
        ("ASSETS_DIR", config.ASSETS_DIR),
    ):
        print(f"[{'OK' if path.exists() else 'WARN'}] dir {label}: {path}")

    # 4. External workers / engines (optional depending on active workflow)
    optional_checks = (
        ("ENV_PARSE_PYTHON", _check_executable(config.ENV_PARSE_PYTHON), config.ENV_PARSE_PYTHON or "(unset)"),
        ("ENV_FINAL_PARSE_PYTHON", _check_executable(config.ENV_FINAL_PARSE_PYTHON), config.ENV_FINAL_PARSE_PYTHON or "(unset)"),
        ("MOSS_MODEL_PATH", bool(config.MOSS_MODEL_PATH and config.MOSS_MODEL_PATH.exists()), str(config.MOSS_MODEL_PATH or "(unset)")),
        ("BANQUET_ROOT", bool(config.BANQUET_ROOT and config.BANQUET_ROOT.exists()), str(config.BANQUET_ROOT or "(unset)")),
        ("GPT_SOVITS_ROOT", bool(config.GPT_SOVITS_ROOT and config.GPT_SOVITS_ROOT.exists()), str(config.GPT_SOVITS_ROOT or "(unset)")),
        ("COSYVOICE3_ROOT", bool(config.COSYVOICE3_ROOT and config.COSYVOICE3_ROOT.exists()), str(config.COSYVOICE3_ROOT or "(unset)")),
        ("DIARIZEN_MODEL_PATH", bool(config.DIARIZEN_MODEL_PATH and config.DIARIZEN_MODEL_PATH.exists()), str(config.DIARIZEN_MODEL_PATH or "(unset)")),
    )
    for label, ok, desc in optional_checks:
        tag = "OK" if ok else "WARN"
        print(f"[{tag}] {label}: {desc}")

    print(f"\nSummary: {missing_required} required item(s) missing.")
    return 1 if (strict and missing_required > 0) else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any required package or FFmpeg is missing")
    args = parser.parse_args()
    raise SystemExit(run_doctor(strict=args.strict))


if __name__ == "__main__":
    main()
