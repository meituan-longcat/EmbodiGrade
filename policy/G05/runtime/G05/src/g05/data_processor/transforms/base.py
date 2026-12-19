# SPDX-License-Identifier: LicenseRef-G0.5-Community-1.0
# Copyright (c) 2026 Galaxea
# Modified by EmbodiGrade contributors from GalaxeaVLA revision 89f2322.

"""Base classes for data transforms.

Only depends on the Python standard library, keeping it lightweight enough for upstream modules
such as ``g05.utils.data.normalizer`` to import safely without processor cycles.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any


class BaseActionStateTransform(ABC):
    """
    Unified base class for all data transforms.

    Attributes:
        invertible: whether the transform is invertible. If True, backward must
            recover the input to forward.
    """

    invertible: bool = True  # Subclasses may override.
    rtol: float = 1e-5
    atol: float = 1e-5

    @abstractmethod
    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Forward transform."""
        raise NotImplementedError

    def backward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Backward transform. Non-invertible transforms return the original batch by default."""
        if not self.invertible:
            return batch
        raise NotImplementedError(
            f"{self.__class__.__name__} is marked as invertible but backward() is not implemented"
        )
