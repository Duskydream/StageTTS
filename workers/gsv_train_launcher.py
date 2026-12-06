"""Run GPT-SoVITS training and feature-extraction scripts with Windows memory patches."""
from __future__ import annotations

import functools
import os
import runpy
import sys
from pathlib import Path
from typing import Any, Callable


def patch_windows_dataloader(data_loader_cls: type[Any] | None = None) -> None:
    """Force PyTorch DataLoader single-process mode to prevent Windows spawn MemoryError."""
    if data_loader_cls is None:
        from torch.utils.data import DataLoader as data_loader_cls

    orig_init = data_loader_cls.__init__
    if getattr(orig_init, "_stagetts_patched", False):
        return

    @functools.wraps(orig_init)
    def _single_process_init(self: Any, *args: Any, **kwargs: Any) -> None:
        if len(args) > 5:
            patched_args = list(args)
            patched_args[5] = 0
            args = tuple(patched_args)
        else:
            kwargs["num_workers"] = 0
        kwargs["persistent_workers"] = False
        kwargs["prefetch_factor"] = None
        orig_init(self, *args, **kwargs)

    _single_process_init._stagetts_patched = True  # type: ignore[attr-defined]
    data_loader_cls.__init__ = _single_process_init


def patch_lightning_atomic_save(
    cloud_io_mod: Any | None = None,
    torch_io_mod: Any | None = None,
    save_fn: Callable[[Any, Any], Any] | None = None,
) -> None:
    """Stream Lightning checkpoints straight to disk instead of buffering ~1 GB in BytesIO."""
    if cloud_io_mod is None:
        try:
            from lightning_fabric.plugins.io import torch_io as default_torch_io
            from lightning_fabric.utilities import cloud_io as cloud_io_mod

            if torch_io_mod is None:
                torch_io_mod = default_torch_io
        except ImportError:
            return
    if save_fn is None:
        import torch

        save_fn = torch.save

    orig_save = getattr(cloud_io_mod, "_atomic_save", None)
    if orig_save is None or getattr(orig_save, "_stagetts_patched", False):
        return

    @functools.wraps(orig_save)
    def _streaming_atomic_save(checkpoint: dict[str, Any], filepath: Any) -> None:
        raw_path = str(filepath)
        if "://" in raw_path:
            orig_save(checkpoint, filepath)
            return
        target = Path(raw_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        try:
            save_fn(checkpoint, str(tmp))
            os.replace(tmp, target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    _streaming_atomic_save._stagetts_patched = True  # type: ignore[attr-defined]
    cloud_io_mod._atomic_save = _streaming_atomic_save
    if torch_io_mod is not None and hasattr(torch_io_mod, "_atomic_save"):
        torch_io_mod._atomic_save = _streaming_atomic_save


def patch_lightning_teardown() -> None:
    """Skip Lightning's crashing GPU→CPU model teardown after Windows DDP training."""
    try:
        from pytorch_lightning.strategies.strategy import Strategy
        from torch.nn import Module
    except ImportError:
        return
    orig_teardown = Strategy.teardown
    if getattr(orig_teardown, "_stagetts_patched", False):
        return

    @functools.wraps(orig_teardown)
    def _skip_model_cpu_teardown(self: Any) -> None:
        module = self.lightning_module
        if module is None:
            orig_teardown(self)
            return
        module_cls = module.__class__
        orig_cpu = module_cls.cpu

        def _noop_cpu(_self: Module) -> Module:
            return _self

        module_cls.cpu = _noop_cpu  # type: ignore[method-assign]
        try:
            orig_teardown(self)
        finally:
            module_cls.cpu = orig_cpu  # type: ignore[method-assign]

    _skip_model_cpu_teardown._stagetts_patched = True  # type: ignore[attr-defined]
    Strategy.teardown = _skip_model_cpu_teardown  # type: ignore[method-assign]


def patch_transformers_half_load(pretrained_cls: Any | None = None, torch_mod: Any | None = None) -> None:
    """Load transformers weights straight into fp16 when the script runs half precision.

    from_pretrained defaults to fp32, so BERT-large peaks at ~1.7 GB of host RAM
    before the script's own .half() call; loading fp16 directly measures ~250 MB.
    """
    if os.environ.get("is_half") != "True":
        return
    if torch_mod is None:
        try:
            import torch as torch_mod
        except ImportError:
            return
    if pretrained_cls is None:
        try:
            from transformers.modeling_utils import PreTrainedModel as pretrained_cls
        except ImportError:
            return
    if not torch_mod.cuda.is_available():
        return
    orig = pretrained_cls.from_pretrained.__func__
    if getattr(orig, "_stagetts_patched", False):
        return

    @functools.wraps(orig)
    def _half_from_pretrained(cls: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("torch_dtype", torch_mod.float16)
        return orig(cls, *args, **kwargs)

    _half_from_pretrained._stagetts_patched = True  # type: ignore[attr-defined]
    pretrained_cls.from_pretrained = classmethod(_half_from_pretrained)  # type: ignore[method-assign]


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: gsv_train_launcher.py <script_path> [script_args...]")

    # 不要 resolve()：GSV 目录常是跨盘 junction，解析后 sys.path 落到另一个盘，
    # 而 cwd 仍在原盘，tools/i18n 的 os.path.relpath(__file__) 会跨盘抛 ValueError。
    target = Path(sys.argv[1]).absolute()
    cwd_str = str(Path.cwd())
    target_dir = str(target.parent)

    sys.argv = [sys.argv[1], *sys.argv[2:]]
    for entry in (cwd_str, target_dir):
        if entry not in sys.path:
            sys.path.insert(0, entry)

    patch_windows_dataloader()
    patch_lightning_atomic_save()
    patch_lightning_teardown()
    patch_transformers_half_load()
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
