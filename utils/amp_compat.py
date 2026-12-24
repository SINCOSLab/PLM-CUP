"""
PyTorch 2.x / CPU / BF16 AMP & scheduler compatibility helpers for PLM-CUP.
"""

from contextlib import nullcontext
import inspect
import torch
import torch.optim as optim


def safe_torch_load(path, map_location=None):
    """Load checkpoint tensors safely without PyTorch 2.x weights_only warnings."""
    kwargs = {}
    if map_location is not None:
        kwargs["map_location"] = map_location
    sig = inspect.signature(torch.load)
    if "weights_only" in sig.parameters:
        kwargs["weights_only"] = True
    return torch.load(path, **kwargs)


def pretrained_dtype_kwargs(dtype):
    """Return version-safe Hugging Face from_pretrained dtype kwargs without deprecation warnings."""
    if dtype is None:
        return {}
    try:
        import transformers

        parts = []
        for token in str(transformers.__version__).split(".")[:2]:
            digits = "".join(ch for ch in token if ch.isdigit())
            parts.append(int(digits) if digits else 0)
        version_tuple = tuple(parts)
        if version_tuple >= (4, 56):
            return {"dtype": dtype}
    except Exception:
        pass
    return {"torch_dtype": dtype}


def resolve_device_type(device) -> str:
    if isinstance(device, torch.device):
        return device.type
    return torch.device(str(device)).type


def make_reduce_lr_on_plateau(
    optimizer,
    mode="min",
    factor=0.2,
    patience=30,
    min_lr=5e-5,
    verbose=True,
):
    """Build ReduceLROnPlateau safely on PyTorch 2.0 through 2.15+."""
    kwargs = dict(
        mode=mode,
        factor=factor,
        patience=patience,
        min_lr=min_lr,
    )
    sig = inspect.signature(optim.lr_scheduler.ReduceLROnPlateau.__init__)
    if "verbose" in sig.parameters:
        kwargs["verbose"] = verbose
    return optim.lr_scheduler.ReduceLROnPlateau(optimizer, **kwargs)


def make_autocast(device, dtype=None, enabled=True):
    """Version- and device-safe autocast context manager."""
    device_type = resolve_device_type(device)
    if not enabled or device_type not in ("cuda", "cpu"):
        return nullcontext()
    if device_type == "cpu" and dtype == torch.float16:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        kwargs = {"device_type": device_type, "enabled": True}
        if dtype is not None:
            kwargs["dtype"] = dtype
        return torch.amp.autocast(**kwargs)
    if device_type == "cuda":
        kwargs = {"enabled": True}
        if dtype is not None:
            kwargs["dtype"] = dtype
        return torch.cuda.amp.autocast(**kwargs)
    return nullcontext()


def make_grad_scaler(
    device,
    enabled=True,
    init_scale=2.0**16,
    growth_factor=2.0,
    backoff_factor=0.5,
    growth_interval=2000,
):
    """Version- and device-safe GradScaler (returns None when disabled or non-CUDA)."""
    device_type = resolve_device_type(device)
    if not enabled or device_type != "cuda":
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(
            "cuda",
            init_scale=init_scale,
            growth_factor=growth_factor,
            backoff_factor=backoff_factor,
            growth_interval=growth_interval,
        )
    return torch.cuda.amp.GradScaler(
        init_scale=init_scale,
        growth_factor=growth_factor,
        backoff_factor=backoff_factor,
        growth_interval=growth_interval,
    )


def resolve_runtime_amp(amp_mode: str, device, model_is_fp16: bool):
    """Resolve effective runtime precision policy across CUDA/CPU/MPS."""
    device_type = resolve_device_type(device)

    if device_type != "cuda":
        return {
            "effective_mode": "fp32",
            "autocast_enabled": False,
            "autocast_dtype": None,
            "use_grad_scaler": False,
        }

    if amp_mode == "legacy":
        if model_is_fp16:
            return {
                "effective_mode": "legacy_fp16",
                "autocast_enabled": True,
                "autocast_dtype": torch.float16,
                "use_grad_scaler": False,
            }
        return {
            "effective_mode": "fp16_amp",
            "autocast_enabled": True,
            "autocast_dtype": torch.float16,
            "use_grad_scaler": True,
        }

    if amp_mode == "bf16":
        bf16_ok = False
        if torch.cuda.is_available() and hasattr(torch.cuda, "is_bf16_supported"):
            sig = inspect.signature(torch.cuda.is_bf16_supported)
            if "including_emulation" in sig.parameters:
                bf16_ok = torch.cuda.is_bf16_supported(including_emulation=False)
            else:
                major, _ = torch.cuda.get_device_capability()
                bf16_ok = major >= 8 and torch.cuda.is_bf16_supported()
        if bf16_ok and not model_is_fp16:
            return {
                "effective_mode": "bf16",
                "autocast_enabled": True,
                "autocast_dtype": torch.bfloat16,
                "use_grad_scaler": False,
            }
        return {
            "effective_mode": "fp16_amp" if not model_is_fp16 else "legacy_fp16",
            "autocast_enabled": True,
            "autocast_dtype": torch.float16,
            "use_grad_scaler": not model_is_fp16,
        }

    if amp_mode == "fp16_amp":
        return {
            "effective_mode": "fp16_amp" if not model_is_fp16 else "legacy_fp16",
            "autocast_enabled": True,
            "autocast_dtype": torch.float16,
            "use_grad_scaler": not model_is_fp16,
        }

    if amp_mode == "fp32":
        return {
            "effective_mode": "fp32",
            "autocast_enabled": False,
            "autocast_dtype": None,
            "use_grad_scaler": False,
        }

    raise ValueError(f"Unsupported amp_mode: {amp_mode}")
