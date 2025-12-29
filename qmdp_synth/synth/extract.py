from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional
import numpy as np

from ..gates import GATESET, apply_unitary_state, apply_unitary_rho, su2_to_quat, quat_distance, Quaternion
from ..bloch import psi_from_angles, angles_from_psi, rho_from_bloch
from ..noise import KrausChannel
from ..discretize.pure_grid import PureGrid
from ..discretize.mixed_grid import MixedGrid
from ..discretize.quat_grid import QuatGrid, QuatIndexer
from ..mdp.types import Policy

@dataclass
class ExtractorPure:
    grid: PureGrid
    policy: Policy
    target_sid: int
    max_len: int = 80
    num_rollouts: int = 100
    reshuffle: bool = True
    seed: int = 0

    def extract(self, start_psi: np.ndarray) -> Optional[List[str]]:
        rng = np.random.default_rng(self.seed)
        best: Optional[List[str]] = None

        for _ in range(self.num_rollouts):
            psi = start_psi.copy()
            seq: List[str] = []
            visited = set()

            for t in range(self.max_len):
                th, ph = angles_from_psi(psi)
                sid = self.grid.state_id_from_angles(th, ph)
                if sid == self.target_sid:
                    if best is None or len(seq) < len(best):
                        best = seq
                    break

                key = (sid, t)
                if key in visited:
                    break
                visited.add(key)

                a = self.policy.action_of(sid)
                if self.reshuffle:
                    ths, phs = self.grid.sample_angles_in_cell(sid, rng)
                    psi_rep = psi_from_angles(ths, phs)
                    psi = apply_unitary_state(GATESET[a], psi_rep)
                else:
                    psi = apply_unitary_state(GATESET[a], psi)

                seq.append(a)

        return best

@dataclass
class ExtractorMixed:
    grid: MixedGrid
    policy: Policy
    target_lm: tuple[int, int]  # (lt, mt)
    max_len: int = 120
    num_rollouts: int = 120
    reshuffle: bool = True
    seed: int = 0
    noise: KrausChannel | None = None

    def extract(self, start_rho: np.ndarray) -> Optional[List[str]]:
        rng = np.random.default_rng(self.seed)
        lt, mt = self.target_lm
        best: Optional[List[str]] = None

        def coords_from_rho(rho: np.ndarray) -> tuple[float, float, float]:
            X = np.array([[0,1],[1,0]], dtype=np.complex128)
            Y = np.array([[0,-1j],[1j,0]], dtype=np.complex128)
            Z = np.array([[1,0],[0,-1]], dtype=np.complex128)
            rx = float(np.real(np.trace(rho @ X)))
            ry = float(np.real(np.trace(rho @ Y)))
            rz = float(np.real(np.trace(rho @ Z)))
            rr = float(np.sqrt(rx*rx + ry*ry + rz*rz))
            if rr < 1e-15:
                return 0.0, 0.0, 0.0
            th = float(np.arccos(np.clip(rz/rr, -1, 1)))
            ph = float(np.mod(np.arctan2(ry, rx), 2*np.pi))
            return rr, th, ph

        for _ in range(self.num_rollouts):
            rho = start_rho.copy()
            seq: List[str] = []
            visited = set()

            for t in range(self.max_len):
                r, th, ph = coords_from_rho(rho)
                sid = self.grid.state_id_from_coords(r, th, ph)
                l, m, q = self.grid.decode(sid)

                # success criterion: angle bins match and q is "high enough"
                # (you can tighten this if you want)
                if (l == lt and m == mt and q >= self.grid.k - 2):
                    if best is None or len(seq) < len(best):
                        best = seq
                    break

                key = (sid, t)
                if key in visited:
                    break
                visited.add(key)

                a = self.policy.action_of(sid)
                if self.reshuffle:
                    rr, ths, phs = self.grid.sample_coords_in_cell(sid, rng)
                    rho_rep = rho_from_bloch(rr, ths, phs)
                    rho = apply_unitary_rho(GATESET[a], rho_rep)
                else:
                    rho = apply_unitary_rho(GATESET[a], rho)

                if self.noise is not None:
                    rho = self.noise.apply(rho)

                seq.append(a)

        return best

@dataclass
class ExtractorQuat:
    """
    Extract a gate sequence for gate compilation (unitary synthesis) using quaternion grid policy.
    """
    grid: QuatGrid
    policy: Policy
    indexer: QuatIndexer
    target_q: Quaternion
    eps_reward: float = 0.3
    max_len: int = 80
    num_rollouts: int = 120
    seed: int = 0

    def extract(self) -> Optional[List[str]]:
        rng = np.random.default_rng(self.seed)
        best: Optional[List[str]] = None

        for _ in range(self.num_rollouts):
            U = np.eye(2, dtype=np.complex128)
            seq: List[str] = []
            visited = set()

            for t in range(self.max_len):
                q = su2_to_quat(U)
                if quat_distance(q, self.target_q) < self.eps_reward:
                    if best is None or len(seq) < len(best):
                        best = seq
                    break

                key = self.grid.key_from_quat(q)
                if not self.indexer.has(key):
                    # unseen state under induced MDP -> stop this rollout
                    break
                sid = self.indexer.get(key)

                vkey = (sid, t)
                if vkey in visited:
                    break
                visited.add(vkey)

                a = self.policy.action_of(sid)
                U = GATESET[a] @ U
                seq.append(a)

        return best
