# Validation — November 4, 2026

## Results

**18 tests passed** using the built-in wrapper test double.
**The same 18 tests passed** using `comfy/patcher_extension.py` retrieved from
the official ComfyUI master branch on this date. These are two runs of the
same test suite, not 36 different tests.

Test environment: macOS arm64, Python 3.14, PyTorch 2.15.0, CPU.
NumPy was not installed, which caused a PyTorch warning. Neither the module
nor the tests use NumPy, and all tensor calculations passed. PyTorch was
installed in a temporary environment solely for this validation.

## Verified behavior

- Only the new `CyberKreaEnhancerAdvanced` node is registered.
- Text-fusion outputs and diagnostics exactly match the reference excerpt
  from the archive for strength values `0`, `0.25`, `1` and `2`, in float32,
  float16 and bfloat16, using synthetic modules with the expected tensor layout.
- Relative token deltas remain within the original cap, allowing for rounding
  in lower precision.
- The runtime combines enhancement and text_scale as expected.
- Disabled and fully neutral settings exactly match the baseline.
- Text scaling alone uses the original fusion forward function.
- Transformer options are found in both positional and keyword arguments.
- Unexpected dimensions and tensor ranks use the original function,
  forwarding the mask and transformer options.
- Temporary methods and the runtime context are restored after normal
  execution, text-fusion errors and executor errors.
- Reapplying the node does not stack its wrapper; the input branch,
  configuration and other wrappers are preserved.
- Debug mode writes diagnostics; with debug disabled, step/sigma statistics
  are not computed.
- Non-finite settings fall back to defaults; out-of-range values are clamped.
- An incompatible model is clearly rejected when enhancement is active.
- Nested calls apply text_scale once.
- Concurrent patched clones sharing underlying modules retain their own scales.

## Limitations

These tests replace the complete ComfyUI ModelPatcher object with a test
double implementing corresponding clone and wrapper interfaces. The
text-fusion test modules follow Krea2's tensor path but contain neither real
checkpoint weights nor complete attention blocks.

No complete workflow using a Krea2 checkpoint has been generated. These
results support the error handling and numerical preservation of the profile;
they do not demonstrate visual quality improvements or complete compatibility
with all loaders, GPUs and other custom nodes.

## Source code reviewed

The official [Krea2 implementation](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/krea2/model.py)
confirms the text-fusion path, the `txtmlp` stage and the position of
`transformer_options` in the wrapper call.
The [wrapper implementation](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/patcher_extension.py)
and [ModelPatcher](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/model_patcher.py)
were used to check registration and clone behavior.
These links follow the master branch and may change over time.
