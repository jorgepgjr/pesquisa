"""ISEC (Iterative over-Segmentation via Edge Clustering) adapted for modern SciPy/scikit-image.

Original implementation by Marcelo Mendonça and Luciano Oliveira:
https://github.com/marcelo-mendonca/ISEC
"""

from .isec import ISEC, isec

__all__ = ["ISEC", "isec"]
