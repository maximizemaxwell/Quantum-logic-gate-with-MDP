from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class PureGrid:
    """
    Pure-state Bloch sphere discretization into (l,m) with eps = pi/k.
    Polar caps: l==0 or l==k-1 => m ignored.
    """
    k: int

    @property
    def eps(self) -> float:
        return np.pi / self.k

    def num_states(self) -> int:
        if self.k < 3:
            raise ValueError("k must be >= 3")
        return 2 + (self.k - 2) * (2 * self.k - 1)

    def encode(self, l: int, m: int) -> int:
        if l == 0:
            return 0
        if l == self.k - 1:
            return 1
        mmax = 2 * self.k - 1
        return 2 + (l - 1) * mmax + m

    def decode(self, sid: int) -> tuple[int, int]:
        if sid == 0:
            return 0, 0
        if sid == 1:
            return self.k - 1, 0
        sid2 = sid - 2
        mmax = 2 * self.k - 1
        l = 1 + sid2 // mmax
        m = sid2 % mmax
        return int(l), int(m)

    def state_id_from_angles(self, theta: float, phi: float) -> int:
        eps = self.eps
        theta = float(np.clip(theta, 0.0, np.pi))
        phi = float(np.mod(phi, 2.0 * np.pi))

        l = int(theta // eps)
        l = min(max(l, 0), self.k - 1)

        if l == 0 or l == self.k - 1:
            return self.encode(l, 0)

        m = int(phi // eps)
        m = min(max(m, 0), 2 * self.k - 2)
        return self.encode(l, m)

    def sample_angles_in_cell(self, sid: int, rng: np.random.Generator) -> tuple[float, float]:
        l, m = self.decode(sid)
        eps = self.eps

        if l == 0:
            theta = rng.uniform(0.0, eps)
            phi = rng.uniform(0.0, 2.0 * np.pi)
        elif l == self.k - 1:
            theta = rng.uniform(np.pi - eps, np.pi)
            phi = rng.uniform(0.0, 2.0 * np.pi)
        else:
            theta = rng.uniform(l * eps, (l + 1) * eps)
            phi = rng.uniform(m * eps, (m + 1) * eps)

        return float(theta), float(phi)

