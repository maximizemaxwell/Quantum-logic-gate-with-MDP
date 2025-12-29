from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class KrausChannel:
    ops: list[np.ndarray]  # list of (2,2) complex

    def apply(self, rho: np.ndarray) -> np.ndarray:
        out = np.zeros((2, 2), dtype=np.complex128)
        for E in self.ops:
            out += E @ rho @ E.conj().T
        # symmetrize for stability
        out = 0.5 * (out + out.conj().T)
        return out

def amplitude_damping(gamma: float) -> KrausChannel:
    g = float(np.clip(gamma, 0.0, 1.0))
    E0 = np.array([[1, 0], [0, np.sqrt(1 - g)]], dtype=np.complex128)
    E1 = np.array([[0, np.sqrt(g)], [0, 0]], dtype=np.complex128)
    return KrausChannel([E0, E1])

def dephasing(p: float) -> KrausChannel:
    p = float(np.clip(p, 0.0, 1.0))
    I = np.eye(2, dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    E0 = np.sqrt(1 - p) * I
    E1 = np.sqrt(p) * Z
    return KrausChannel([E0, E1])

def compose_channels(ch1: KrausChannel, ch2: KrausChannel) -> KrausChannel:
    """
    ch = ch2 ∘ ch1  (apply ch1 then ch2)
    """
    ops: list[np.ndarray] = []
    for E2 in ch2.ops:
        for E1 in ch1.ops:
            ops.append(E2 @ E1)
    return KrausChannel(ops)
