from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ..gates import Quaternion

@dataclass(frozen=True)
class QuatGrid:
    """
    Discretize quaternion components (a,b,c,d) in [-1,1] into k bins each.
    Step = 2/k. We then *use only visited states* to keep the MDP finite in practice.
    """
    k: int

    @property
    def step(self) -> float:
        return 2.0 / self.k

    def key_from_quat(self, q: Quaternion) -> tuple[int, int, int, int]:
        v = q.normalized().as_vec()
        # map [-1,1] -> [0,k-1]
        idx = []
        for x in v:
            t = (float(x) + 1.0) / 2.0  # [0,1]
            i = int(np.floor(t * self.k))
            i = min(max(i, 0), self.k - 1)
            idx.append(i)
        return (idx[0], idx[1], idx[2], idx[3])

class QuatIndexer:
    """
    Dynamic indexer for visited quaternion-cells -> consecutive state ids.
    This lets us build a finite induced MDP from rollouts.
    """
    def __init__(self) -> None:
        self._map: dict[tuple[int,int,int,int], int] = {}

    def get_or_add(self, key: tuple[int,int,int,int]) -> int:
        if key in self._map:
            return self._map[key]
        sid = len(self._map)
        self._map[key] = sid
        return sid

    def get(self, key: tuple[int,int,int,int]) -> int:
        return self._map[key]

    def has(self, key: tuple[int,int,int,int]) -> bool:
        return key in self._map

    def size(self) -> int:
        return len(self._map)

    def keys(self) -> list[tuple[int,int,int,int]]:
        return list(self._map.keys())
