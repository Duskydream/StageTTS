"""Prepare and check the WhisperX runtime without loading any models."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version


class WhisperXRuntimeError(RuntimeError):
    """Raised when the ASR stage must stop before loading its models."""


@dataclass
class _AudioMetaData:
    sample_rate: int
    num_frames: int
    num_channels: int
    bits_per_sample: int
    encoding: str


def _version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "未安装"


def prepare_whisperx():
    """Apply the known TorchAudio shim and resolve the actual, lazily imported ASR APIs."""
    torch_audio_version = _version("torchaudio")
    pyannote_version = _version("pyannote.audio")
    whisperx_version = _version("whisperx")
    try:
        import torchaudio

        # Pyannote 3.4 references the old TorchAudio interfaces at import and VAD initialization.
        # WhisperX supplies waveform tensors to Pyannote and does not use its file metadata reader.
        if torch_audio_version.startswith("2.9.") and pyannote_version == "3.4.0":
            if not hasattr(torchaudio, "AudioMetaData"):
                torchaudio.AudioMetaData = _AudioMetaData
            if not hasattr(torchaudio, "list_audio_backends"):
                import soundfile

                soundfile.available_formats()
                torchaudio.list_audio_backends = lambda: ["soundfile"]

        import whisperx
        from whisperx.alignment import align, load_align_model
        from whisperx.asr import load_model
        from whisperx.vads.pyannote import Binarize, Pyannote
        from whisperx.vads.vad import Vad

        if not all(callable(api) for api in (whisperx.load_audio, load_model, load_align_model, align, Binarize, Pyannote, Vad)):
            raise RuntimeError("缺少可用的 WhisperX 转写、对齐或 Pyannote VAD 接口")
        if not shutil.which("ffmpeg"):
            raise RuntimeError("PATH 中找不到 FFmpeg")
    except Exception as exc:
        raise WhisperXRuntimeError(
            f"WhisperX 环境预检失败，已阻止语音识别启动。Python={sys.executable}，"
            f"whisperx={whisperx_version}，pyannote.audio={pyannote_version}，torchaudio={torch_audio_version}。"
            f"{type(exc).__name__}: {exc}"
        ) from exc
    return whisperx


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configured", action="store_true", help="Check the configured env_parse from the backend environment.")
    args = parser.parse_args()
    if args.configured:
        from backend import config

        executable = config.ENV_PARSE_PYTHON
        if executable in {"python", "/path/to/env_parse/bin/python"} and not config.is_banquet_configured():
            print("[StageTTS] 跳过部署预检（未配置解析环境）", flush=True)
            return 0
        try:
            return subprocess.run([executable, "-m", "workers.whisperx_runtime"], timeout=120).returncode
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"[StageTTS] 无法完成 WhisperX 环境预检（ENV_PARSE_PYTHON={executable}）：{exc}", file=sys.stderr)
            return 1

    try:
        prepare_whisperx()
    except WhisperXRuntimeError as exc:
        print(f"[StageTTS] {exc}", file=sys.stderr)
        return 1
    print("[StageTTS] WhisperX 环境预检通过", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
