from __future__ import annotations
from dataclasses import dataclass
import numpy as np

ComplexMat = np.ndarray
Vec2 = np.ndarray
Vec4 = np.ndarray

def gate_I() -> ComplexMat:
    return np.eye(2, dtype=np.complex128)

def gate_H() -> ComplexMat:
    return (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=np.complex128)

def gate_T() -> ComplexMat:
    return np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=np.complex128)

GATESET = {"I": gate_I(), "H": gate_H(), "T": gate_T()}
ACTIONS = {"I", "H", "T"}

def apply_unitary_state(U: ComplexMat, psi: Vec2) -> Vec2:
    out = U @ psi
    n = np.linalg.norm(out)
    if n == 0:
        raise ValueError("Resulting state has zero norm.")
    return out / n

def apply_unitary_rho(U: ComplexMat, rho: ComplexMat) -> ComplexMat:
    return U @ rho @ U.conj().T

@dataclass
class Quaternion:
    a: float
    b: float
    c: float
    d: float

    def as_vec(self) -> Vec4:
        return np.array([self.a, self.b, self.c, self.d], dtype=np.float64)

    def normalized(self) -> "Quaternion":
        v = self.as_vec()
        n = float(np.linalg.norm(v))
        if n == 0:
            raise ValueError("Cannot normalize a zero quaternion.")
        v /= n
        return Quaternion(float(v[0]), float(v[1]), float(v[2]), float(v[3]))

def quat_to_su2(q: Quaternion) -> ComplexMat:
    # U(a,b,c,d) = [[a+ib,  -c+id],[c+id, a-ib]]
    a, b, c, d = q.a, q.b, q.c, q.d
    return np.array([[a + 1j*b,  -c + 1j*d],
                     [c + 1j*d,   a - 1j*b]], dtype=np.complex128)

def su2_to_quat(U: ComplexMat) -> Quaternion:
    a = float(np.real(U[0, 0]))
    b = float(np.imag(U[0, 0]))
    c = float(np.real(U[1, 0]))
    d = float(np.imag(U[1, 0]))
    return Quaternion(a, b, c, d).normalized()

def quat_distance(q1: Quaternion, q2: Quaternion) -> float:
    return float(np.linalg.norm(q1.as_vec() - q2.as_vec()))
