"""Fish Audio Drama 3 standalone extension for reForge (port of ComfyUI-Drama3)."""
try:
    from .nodes import comfy_entrypoint
except ImportError:
    comfy_entrypoint = None

WEB_DIRECTORY = "./web"

__all__ = ["comfy_entrypoint", "WEB_DIRECTORY"]
