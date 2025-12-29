from __future__ import annotations
import numpy as np
from ..bloch import fidelity_pure as fidelity_pure

def _sqrtm_psd(A: np.ndarray) -> np.ndarray:
    # A should be Hermitian PSD
    A = 0.5 * (A + A.conj().T)
    w, V = np.linalg.eigh(A)
    w = np.clip(w, 0.0, None)
    return (V * np.sqrt(w)) @ V.conj().T

def fidelity_mixed(rho: np.ndarray, sigma: np.ndarray) -> float:
    """
    Uhlmann fidelity: F(rho,sigma) = (Tr sqrt(sqrt(rho) sigma sqrt(rho)))^2
    """
    rho = 0.5 * (rho + rho.conj().T)
    sigma = 0.5 * (sigma + sigma.conj().T)

    sr = _sqrtm_psd(rho)
    inner = sr @ sigma @ sr
    s_inner = _sqrtm_psd(inner)
    f = float(np.real(np.trace(s_inner)) ** 2)
    # numerical clamp
    return float(np.clip(f, 0.0, 1.0))
