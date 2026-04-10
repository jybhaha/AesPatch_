"""Target model loaders for AesPatch."""

from .nima import load_nima
from .musiq import load_musiq
from .laion_aesthetics import load_laion_aesthetics
from .pyiqa_iaa_metrics import load_pyiqa_iaa

__all__ = [
    "load_nima",
    "load_musiq",
    "load_laion_aesthetics",
    "load_pyiqa_iaa",
]
