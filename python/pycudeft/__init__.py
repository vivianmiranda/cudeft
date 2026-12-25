"""Compatibility alias so legacy `import pycudeft` code continues to work."""

from cudeft import b_mmm, has_gpu, p_mm, __version__

__all__ = ["p_mm", "b_mmm", "has_gpu", "__version__"]
