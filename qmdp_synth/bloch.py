from __future__ import annotations
import numpy as np

StateVec = np.ndarray
Rho = np.ndarray

def psi_from_angles(theta: float, phi: float) -> StateVec:
    return np.array([np.cos(theta / 2.0),
                     np.exp(1j * phi) * np.sin(theta / 2.0)], dtype=np.complex128)

def angles_from_psi(psi: StateVec) -> tuple[float, float]:
    psi = psi / np.linalg.norm(psi)
    a = float(np.clip(np.abs(psi[0]), 0.0, 1.0))
    theta = 2.0 * np.arccos(a)

    if np.abs(psi[0]) < 1e-12:
        phi = np.angle(psi[1])
    else:
        phi = np.angle(psi[1]) - np.angle(psi[0])

    phi = float(np.mod(phi, 2.0 * np.pi))
    theta = float(np.clip(theta, 0.0, np.pi))
    return theta, phi

def rho_from_psi(psi: StateVec) -> Rho:
    psi = (psi / np.linalg.norm(psi)).reshape(2, 1)
    return psi @ psi.conj().T

def fidelity_pure(psi: StateVec, phi: StateVec) -> float:
    psi = psi / np.linalg.norm(psi)
    phi = phi / np.linalg.norm(phi)
    return float(np.abs(np.vdot(psi, phi)) ** 2)

def rho_from_bloch(r: float, theta: float, phi: float) -> Rho:
    """
    Build density matrix from Bloch vector magnitude r in [0,1] and angles (theta, phi).
    rho = (I + r * n·sigma)/2 where n = (sinθ cosφ, sinθ sinφ, cosθ).
    """
    r = float(np.clip(r, 0.0, 1.0))
    theta = float(np.clip(theta, 0.0, np.pi))
    phi = float(np.mod(phi, 2.0 * np.pi))

    nx = np.sin(theta) * np.cos(phi)
    ny = np.sin(theta) * np.sin(phi)
    nz = np.cos(theta)

    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    I = np.eye(2, dtype=np.complex128)

    rho = 0.5 * (I + r * (nx * X + ny * Y + nz * Z))
    # numerical symmetrization
    rho = 0.5 * (rho + rho.conj().T)
    return rho
