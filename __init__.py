"""Standalone CyberKrea Enhancer Advanced custom node for ComfyUI."""

from .nodes import CyberKreaEnhancerAdvanced

NODE_CLASS_MAPPINGS = {"CyberKreaEnhancerAdvanced": CyberKreaEnhancerAdvanced}
NODE_DISPLAY_NAME_MAPPINGS = {
    "CyberKreaEnhancerAdvanced": "CyberKrea Enhancer Advanced",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
