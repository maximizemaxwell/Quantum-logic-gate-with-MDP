from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class MixedGrid:
    """
    Mixed-state Bloch ball discretization into (l,m,q)
    eps = pi/k (angles), delta = 1/k (radius bins).
    """
    k: int

    @property
    def eps(self) -> float:
        return np.pi / self.k

    @property
    def delta(self) -> float:
        return 1.0 / self.k

    def num_states(self) -> int:
        # polar caps for each q bin => 2*k
        # middle: (k-2) * (2k-1) * k
        if self.k < 3:
            raise ValueError("k must be >= 3")
        return 2 * self.k + (self.k - 2) * (2 * self.k - 1) * self.k

    def encode(self, l: int, m: int, q: int) -> int:
        # pack with ordering: polar parts first
        if l == 0:
            return q  # 0..k-1
        if l == self.k - 1:
            return self.k + q  # k..2k-1

        # middle offset
        offset = 2 * self.k
        mmax = 2 * self.k - 1
        # l ranges 1..k-2
        idx = (l - 1) * (mmax * self.k) + m * self.k + q
        return offset + idx

    def decode(self, sid: int) -> tuple[int, int, int]:
        if sid < self.k:
            return 0, 0, int(sid)
        if sid < 2 * self.k:
            return self.k - 1, 0, int(sid - self.k)

        sid2 = sid - 2 * self.k
        mmax = 2 * self.k - 1
        block = mmax * self.k
        l = 1 + sid2 // block
        rem = sid2 % block
        m = rem // self.k
        q = rem % self.k
        return int(l), int(m), int(q)

    def state_id_from_coords(self, r: float, theta: float, phi: float) -> int:
        eps = self.eps
        delta = self.delta
        r = float(np.clip(r, 0.0, 1.0))
        theta = float(np.clip(theta, 0.0, np.pi))
        phi = float(np.mod(phi, 2.0 * np.pi))

        q = int(r // delta)
        q = min(max(q, 0), self.k - 1)

        l = int(theta // eps)
        l = min(max(l, 0), self.k - 1)

        if l == 0 or l == self.k - 1:
            return self.encode(l, 0, q)

        m = int(phi // eps)
        m = min(max(m, 0), 2 * self.k - 2)
        return self.encode(l, m, q)

    def sample_coords_in_cell(self, sid: int, rng: np.random.Generator) -> tuple[float, float, float]:
        l, m, q = self.decode(sid)
        eps = self.eps
        delta = self.delta

        r = rng.uniform(q * delta, (q + 1) * delta)

        if l == 0:
            theta = rng.uniform(0.0, eps)
            phi = rng.uniform(0.0, 2.0 * np.pi)
        elif l == self.k - 1:
            theta = rng.uniform(np.pi - eps, np.pi)
            phi = rng.uniform(0.0, 2.0 * np.pi)
        else:
            theta = rng.uniform(l * eps, (l + 1) * eps)
            phi = rng.uniform(m * eps, (m + 1) * eps)

        return float(r), float(theta), float(phi)
