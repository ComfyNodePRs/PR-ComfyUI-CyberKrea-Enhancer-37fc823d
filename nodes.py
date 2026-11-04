"""ComfyUI registration and temporary, exception-safe inference patches."""

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import logging
from threading import RLock

import comfy.patcher_extension

from .fusion import _bounded_float, _enhanced_txtfusion_forward, _is_krea2_dm, _step_progress


CONFIG_KEY = "cyberkrea_enhancer_advanced"
WRAPPER_KEY = CONFIG_KEY
LOGGER = logging.getLogger(__name__)
_ACTIVE_MODELS = ContextVar("cyberkrea_active_models", default=())
_PATCH_LOCK = RLock()
_MISSING = object()


@contextmanager
def _temporary_forward(module, replacement):
    # Restore the instance dictionary exactly, including an inherited forward.
    previous = vars(module).get("forward", _MISSING)
    module.forward = replacement
    try:
        yield
    finally:
        if previous is _MISSING:
            delattr(module, "forward")
        else:
            module.forward = previous


def enhancer_wrapper(executor, *args, **kwargs):
    options = kwargs.get("transformer_options")
    if options is None:
        # Native Krea2 passes transformer_options as the sixth positional arg.
        options = args[5] if len(args) > 5 and isinstance(args[5], dict) else {}
    cfg = options.get(CONFIG_KEY, {})
    if not cfg.get("enabled", False):
        return executor(*args, **kwargs)

    dm = executor.class_obj
    if id(dm) in _ACTIVE_MODELS.get():
        return executor(*args, **kwargs)
    if not _is_krea2_dm(dm):
        raise TypeError("CyberKrea Enhancer Advanced requires the native Krea2 12 x 2560 text-fusion layout.")

    strength = _bounded_float(cfg.get("strength", 1.0), 1.0, 0.0, 2.0)
    text_scale = _bounded_float(cfg.get("text_scale", 1.0), 1.0, 0.25, 4.0)
    if strength == 0.0 and text_scale == 1.0:
        return executor(*args, **kwargs)

    # ComfyUI normally samples sequentially. Serialize this module's patched
    # calls because model clones share their underlying torch modules.
    with _PATCH_LOCK:
        original_fusion = dm.txtfusion.forward
        original_mlp = dm.txtmlp.forward
        debug_enabled = bool(cfg.get("debug", False))
        # Avoid GPU-to-CPU synchronization for diagnostics when debug is off.
        progress, sigma = _step_progress(options) if debug_enabled else (0.0, 0.0)

        def enhanced_forward(x, mask=None, transformer_options=None):
            out, debug = _enhanced_txtfusion_forward(
                dm.txtfusion, x, mask=mask,
                transformer_options=transformer_options,
                strength=strength, collect_debug=debug_enabled,
                original_forward=original_fusion,
            )
            if debug is not None:
                LOGGER.info(
                    "[CyberKrea] strength=%.3f text_scale=%.3f progress=%.3f "
                    "sigma=%.6g global=%.6g proj_ratio=%.6g out_rel=%.6g "
                    "out_cos=%.6g clamp=%.6g",
                    strength, text_scale, progress, sigma,
                    debug["global_multiplier"], debug["projector_rms_ratio"],
                    debug["output_rel_delta"], debug["output_cosine"], debug["clamp_mean"],
                )
            return out

        def scaled_forward(*mlp_args, **mlp_kwargs):
            return original_mlp(*mlp_args, **mlp_kwargs) * text_scale

        token = _ACTIVE_MODELS.set(_ACTIVE_MODELS.get() + (id(dm),))
        try:
            with ExitStack() as stack:
                if strength != 0.0:
                    stack.enter_context(_temporary_forward(dm.txtfusion, enhanced_forward))
                if text_scale != 1.0:
                    stack.enter_context(_temporary_forward(dm.txtmlp, scaled_forward))
                return executor(*args, **kwargs)
        finally:
            _ACTIVE_MODELS.reset(token)


class CyberKreaEnhancerAdvanced:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "enabled": ("BOOLEAN", {"default": True}),
            "strength": ("FLOAT", {
                "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                "tooltip": "Text-fusion enhancement. 0 disables this part; 1 preserves the original Advanced profile.",
            }),
            "text_scale": ("FLOAT", {
                "default": 1.0, "min": 0.25, "max": 4.0, "step": 0.05,
                "tooltip": "Multiplies text tokens after txtmlp. 1 is neutral. Independent of strength and CFG.",
            }),
            "debug": ("BOOLEAN", {
                "default": False,
                "tooltip": "Write text-fusion diagnostics to the ComfyUI console; adds overhead.",
            }),
        }}

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "CyberKrea/conditioning"
    DESCRIPTION = (
        "Standalone Krea2 Advanced enhancer. Preserves the original strength profile "
        "and token-relative 0.75 delta cap, with independent post-txtmlp text scaling. "
        "Place after model/LoRA loaders and before the sampler."
    )

    def apply(self, model, enabled=True, strength=1.0, text_scale=1.0, debug=False):
        strength = _bounded_float(strength, 1.0, 0.0, 2.0)
        text_scale = _bounded_float(text_scale, 1.0, 0.25, 4.0)
        active = bool(enabled) and (strength != 0.0 or text_scale != 1.0)
        if active and not _is_krea2_dm(model.get_model_object("diffusion_model")):
            raise TypeError(
                "CyberKrea Enhancer Advanced requires a native Krea2 MODEL "
                "with 12 x 2560 text conditioning. Check the connected model loader."
            )

        patched = model.clone()
        if not all(callable(getattr(patched, name, None)) for name in
                   ("add_wrapper_with_key", "remove_wrappers_with_key")):
            raise RuntimeError("Update ComfyUI: CyberKrea requires the keyed model-wrapper API.")
        wrapper_type = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
        patched.remove_wrappers_with_key(wrapper_type, WRAPPER_KEY)
        options = patched.model_options.setdefault("transformer_options", {})
        # Also remove a copied runtime wrapper, if present in the input options.
        options.get("wrappers", {}).get(wrapper_type, {}).pop(WRAPPER_KEY, None)
        options.pop(CONFIG_KEY, None)
        if active:
            options[CONFIG_KEY] = {
                "enabled": True, "strength": strength,
                "text_scale": text_scale, "debug": bool(debug),
            }
            patched.add_wrapper_with_key(wrapper_type, WRAPPER_KEY, enhancer_wrapper)
        if debug:
            LOGGER.info("[CyberKrea] attached enabled=%s strength=%.3f text_scale=%.3f",
                        bool(enabled), strength, text_scale)
        return (patched,)
