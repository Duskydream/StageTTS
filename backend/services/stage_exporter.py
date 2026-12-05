"""虚拟舞台确定性 MP4 流式导出服务（WebSocket 帧流 → FFmpeg image2pipe + 四轨混音合流）。"""

from __future__ import annotations

import collections
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator

from backend import config
from backend.schemas import ProjectScript, SubtitleBurnMode, SubtitleLayout
from backend.services.media_mixer import (
    _ass_filter_relative,
    _build_drawtext_filter,
    _copy_file_atomic,
    _ffmpeg_has_filter,
    _resolve_background_tracks,
    _resolve_export_dir,
    _resolve_render_window,
    _sanitize_output_filename,
    build_mixed_audio_track,
    check_ffmpeg_available,
    pick_streaming_video_encoder,
    resolve_effective_auto_ducking,
)
from backend.services.subtitles import write_ass_file
from backend.services.task_runner import probe_media_duration

STAGE_EXPORT_ACK_EVERY = 8
MAX_FRAME_BYTES = 16 * 1024 * 1024


class StageRenderHandshake(BaseModel):
    """前端建立虚拟舞台导出 WebSocket 时的握手参数。"""

    width: int = Field(default=1920, ge=320, le=3840)
    height: int = Field(default=1080, ge=180, le=3840)
    fps: int = Field(default=30, ge=10, le=60)
    range_start: Optional[float] = Field(default=None, ge=0.0)
    range_end: Optional[float] = Field(default=None, gt=0.0)
    output_filename: Optional[str] = None
    output_dir: Optional[str] = None
    auto_ducking: Optional[bool] = None
    auto_fit_overflow: bool = True
    burn_watermark: bool = False
    burn_subtitles: SubtitleBurnMode = "none"
    export_ass_sidecar: Optional[SubtitleLayout] = None
    include_hud: bool = True

    @model_validator(mode="after")
    def _validate_range(self) -> "StageRenderHandshake":
        if (
            self.range_start is not None
            and self.range_end is not None
            and self.range_end <= self.range_start
        ):
            raise ValueError("导出区间结束时间必须大于开始时间")
        return self


class StageRenderSession:
    """管理单次虚拟舞台 MP4 流式渲染会话：混音预处理、FFmpeg pipe、背压计数与异常清理。"""

    def __init__(self, script: ProjectScript, req: StageRenderHandshake) -> None:
        if not check_ffmpeg_available():
            raise RuntimeError("未在系统 PATH 中检测到 ffmpeg，请确认已安装 FFmpeg 6.x+。")

        self.script = script
        self.req = req
        # H.264 yuv420p 要求宽高必须为偶数
        self.width = max(320, req.width - (req.width % 2))
        self.height = max(320, req.height - (req.height % 2))
        self.fps = req.fps

        max_seg_end = max((float(seg.end) for seg in script.segments), default=0.0)
        self.timeline_duration = max(float(script.media.duration or 0.0), max_seg_end)
        if self.timeline_duration <= 0:
            raise ValueError("项目总时长为 0，无法导出虚拟舞台成片")

        self.eff_start, self.eff_end, self.is_ranged = _resolve_render_window(
            self.timeline_duration, req.range_start, req.range_end,
        )
        self.clip_dur = round(self.eff_end - self.eff_start, 3)
        self.total_frames = max(1, int(round(self.clip_dur * self.fps)))

        default_name = (
            f"{script.project_id}_stage_{self.eff_start:.1f}s-{self.eff_end:.1f}s.mp4"
            if self.is_ranged
            else f"{script.project_id}_stage.mp4"
        )
        self.target_filename = _sanitize_output_filename(req.output_filename or default_name, ".mp4")
        self.target_dir = _resolve_export_dir(req.output_dir)

        if req.burn_subtitles != "none" and not _ffmpeg_has_filter("ass"):
            raise RuntimeError("当前 FFmpeg 未编译 libass (ass) 滤镜，无法烧录 ASS 硬字幕。")

        self.project_dir = config.WORKSPACE_DIR / script.project_id
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.output_path = (self.project_dir / self.target_filename).resolve()

        # 防止覆盖源文件与分轨文件
        protected = {
            (self.project_dir / "vocals.wav").resolve(),
            (self.project_dir / "bgm.wav").resolve(),
            (self.project_dir / "dubbed_vocals.wav").resolve(),
        }
        if script.media.source_video:
            try:
                protected.add(config.resolve_media_path(script.media.source_video).resolve())
            except ValueError:
                pass
        stems_paths, bgm_path = _resolve_background_tracks(script)
        if bgm_path is not None:
            protected.add(bgm_path.resolve())
        if stems_paths is not None:
            protected.update(p.resolve() for p in stems_paths)
        if Path(self.target_filename).stem.lower() == "input" or self.output_path in protected:
            raise ValueError(f"输出文件名 {self.target_filename} 与项目源文件冲突，请更换文件名")

        self.tmp_dir: Optional[Path] = None
        self.tmp_mp4: Optional[Path] = None
        self.proc: Optional[subprocess.Popen[bytes]] = None
        self._stderr_lines: Deque[str] = collections.deque(maxlen=60)
        self._stderr_thread: Optional[threading.Thread] = None
        self.received_frames = 0
        self._closed = False

    def prepare(self) -> Dict[str, Any]:
        """构建完整四轨混音音频并拉起 FFmpeg image2pipe 编码进程。"""
        self.tmp_dir = Path(
            tempfile.mkdtemp(dir=self.project_dir, prefix=".stagetts_stage_export_")
        )
        try:
            mixed_audio_path = self.tmp_dir / "mixed_audio.wav"
            build_mixed_audio_track(
                self.script,
                mixed_audio_path,
                auto_ducking=self.req.auto_ducking,
                auto_fit_overflow=self.req.auto_fit_overflow,
                range_start=self.eff_start if self.is_ranged else None,
                range_end=self.eff_end if self.is_ranged else None,
                timeline_duration=self.timeline_duration,
            )

            self.tmp_mp4 = self.tmp_dir / self.target_filename
            vf_parts: List[str] = [
                f"scale={self.width}:{self.height}:force_original_aspect_ratio=decrease",
                f"pad={self.width}:{self.height}:(ow-iw)/2:(oh-ih)/2:color=black",
            ]
            if self.req.burn_subtitles != "none":
                ass_path = write_ass_file(
                    self.script,
                    self.req.burn_subtitles,
                    self.tmp_dir / "burn.ass",
                    range_start=self.eff_start if self.is_ranged else None,
                    range_end=self.eff_end if self.is_ranged else None,
                    width=self.width,
                    height=self.height,
                )
                vf_parts.append(_ass_filter_relative(ass_path, self.project_dir))
            if self.req.burn_watermark:
                vf_parts.append(_build_drawtext_filter())

            encoder_args = pick_streaming_video_encoder()
            cmd: List[str] = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "-framerate",
                str(self.fps),
                "-i",
                "pipe:0",
                "-i",
                str(mixed_audio_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-vf",
                ",".join(vf_parts),
                *encoder_args,
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                "-shortest",
                str(self.tmp_mp4),
            ]

            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                cwd=str(self.project_dir),
            )
            self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
            self._stderr_thread.start()

            return {
                "type": "ready",
                "total_frames": self.total_frames,
                "range_start": self.eff_start,
                "range_end": self.eff_end,
                "duration": self.clip_dur,
                "fps": self.fps,
                "width": self.width,
                "height": self.height,
                "ack_every": STAGE_EXPORT_ACK_EVERY,
            }
        except Exception:
            self.abort()
            raise

    def _drain_stderr(self) -> None:
        proc = self.proc
        if proc is None or proc.stderr is None:
            return
        try:
            for raw in proc.stderr:
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    self._stderr_lines.append(line)
        except OSError:
            pass

    def _stderr_tail(self) -> str:
        return "\n".join(self._stderr_lines)[-600:]

    def write_frame(self, frame_bytes: bytes) -> int:
        """向 FFmpeg stdin 写入单帧 JPEG 数据并返回已接收总帧数。"""
        if self._closed or self.proc is None or self.proc.stdin is None:
            raise RuntimeError("导出会话已关闭，无法继续写入帧")
        if not frame_bytes:
            raise ValueError("收到空视频帧数据")
        if len(frame_bytes) > MAX_FRAME_BYTES:
            raise ValueError("单帧图像体积超过 16 MB 上限")
        if self.proc.poll() is not None:
            raise RuntimeError(f"FFmpeg 编码进程意外退出: {self._stderr_tail()}")
        try:
            self.proc.stdin.write(frame_bytes)
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError(f"写入 FFmpeg 帧流失败: {self._stderr_tail() or exc}") from exc
        self.received_frames += 1
        return self.received_frames

    def finish(self) -> Dict[str, Any]:
        """关闭 stdin 等待 FFmpeg 封装完成，原子落盘成片与可选外挂 ASS 字幕。"""
        if self._closed or self.proc is None or self.tmp_mp4 is None:
            raise RuntimeError("导出会话尚未初始化或已关闭")
        if self.received_frames == 0:
            self.abort()
            raise ValueError("未收到任何渲染帧，无法生成成片")

        try:
            if self.proc.stdin is not None and not self.proc.stdin.closed:
                try:
                    self.proc.stdin.flush()
                    self.proc.stdin.close()
                except OSError:
                    pass

            returncode = self.proc.wait(timeout=180)
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=2.0)

            if returncode != 0 or not self.tmp_mp4.is_file():
                raise RuntimeError(f"FFmpeg 虚拟舞台封装失败 (code={returncode}): {self._stderr_tail()}")

            self.tmp_mp4.replace(self.output_path)
            saved_path = (
                _copy_file_atomic(self.output_path, self.target_dir, self.output_path.name)
                if self.target_dir is not None
                else self.output_path
            )

            subtitle_url: Optional[str] = None
            subtitle_saved_path: Optional[str] = None
            if self.req.export_ass_sidecar is not None:
                ass_name = f"{self.output_path.stem}.ass"
                workspace_ass = self.output_path.parent / ass_name
                write_ass_file(
                    self.script,
                    self.req.export_ass_sidecar,
                    workspace_ass,
                    range_start=self.eff_start if self.is_ranged else None,
                    range_end=self.eff_end if self.is_ranged else None,
                    width=self.width,
                    height=self.height,
                )
                subtitle_url = f"/workspace/{self.script.project_id}/{ass_name}"
                copied_ass = (
                    _copy_file_atomic(workspace_ass, self.target_dir, ass_name)
                    if self.target_dir is not None
                    else workspace_ass
                )
                subtitle_saved_path = str(copied_ass)

            out_duration = probe_media_duration(self.output_path) or self.clip_dur
            output_url = f"/workspace/{self.script.project_id}/{self.target_filename}"
            return {
                "project_id": self.script.project_id,
                "output_video": output_url,
                "duration": round(float(out_duration), 3),
                "burn_watermark": self.req.burn_watermark,
                "burn_subtitles": self.req.burn_subtitles,
                "auto_ducking": resolve_effective_auto_ducking(self.script, self.req.auto_ducking),
                "saved_path": str(saved_path),
                "subtitle_url": subtitle_url,
                "subtitle_saved_path": subtitle_saved_path,
            }
        finally:
            self._cleanup()

    def abort(self) -> None:
        """用户取消或断连时立即终止 FFmpeg 子进程并清理临时文件。"""
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin is not None and not proc.stdin.closed:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        self._cleanup()

    def _cleanup(self) -> None:
        self._closed = True
        if self.proc is not None:
            for stream in (self.proc.stdin, self.proc.stderr):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except OSError:
                        pass
            self.proc = None
        if self.tmp_dir is not None:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)
            self.tmp_dir = None
