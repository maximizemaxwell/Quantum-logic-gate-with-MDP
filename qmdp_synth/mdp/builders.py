from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .types import MDP, Transition
from ..gates import GATESET, ACTIONS, apply_unitary_state, apply_unitary_rho, su2_to_quat, quat_distance, Quaternion
from ..bloch import psi_from_angles, angles_from_psi, rho_from_bloch
from ..noise import KrausChannel
from ..discretize.pure_grid import PureGrid
from ..discretize.mixed_grid import MixedGrid
from ..discretize.quat_grid import QuatGrid, QuatIndexer

# ---------------------------
# Pure-state Monte Carlo MDP
# ---------------------------

@dataclass
class MonteCarloBuilderPure:
    grid: PureGrid
    actions: List[str] = None
    samples_per_state: int = 500
    target_sid: int = 0
    seed: int = 0
    make_target_absorbing: bool = True

    def build(self) -> MDP:
        if self.actions is None:
            self.actions = list(ACTIONS)

        rng = np.random.default_rng(self.seed)
        S = self.grid.num_states()

        transitions: Dict[str, List[List[Transition]]] = {a: [list() for _ in range(S)] for a in self.actions}

        for s in range(S):
            if self.make_target_absorbing and s == self.target_sid:
                for a in self.actions:
                    transitions[a][s] = [Transition(self.target_sid, 1.0, 1.0)]
                continue

            for a in self.actions:
                U = GATESET[a]
                counts: Dict[int, int] = {}
                for _ in range(self.samples_per_state):
                    th, ph = self.grid.sample_angles_in_cell(s, rng)
                    psi = psi_from_angles(th, ph)
                    psi2 = apply_unitary_state(U, psi)
                    th2, ph2 = angles_from_psi(psi2)
                    s2 = self.grid.state_id_from_angles(th2, ph2)
                    counts[s2] = counts.get(s2, 0) + 1

                out: List[Transition] = []
                denom = float(self.samples_per_state)
                for s2, c in counts.items():
                    p = c / denom
                    r = 1.0 if s2 == self.target_sid else 0.0
                    out.append(Transition(s2, p, r))

                # normalize
                psum = sum(tr.p for tr in out)
                if psum <= 0:
                    out = [Transition(s, 1.0, 0.0)]
                else:
                    out = [Transition(tr.s2, tr.p / psum, tr.r) for tr in out]

                transitions[a][s] = out

        return MDP(num_states=S, actions=self.actions, transitions=transitions)

# ---------------------------
# Mixed-state Monte Carlo MDP
# ---------------------------

@dataclass
class MonteCarloBuilderMixed:
    grid: MixedGrid
    actions: List[str] = None
    samples_per_state: int = 800
    target_lm: Tuple[int, int] = (0, 0)  # (lt, mt) for angular part
    seed: int = 0
    noise: Optional[KrausChannel] = None
    make_target_absorbing: bool = False  # for noisy, "perfect" target may be unreachable

    def build(self) -> MDP:
        if self.actions is None:
            self.actions = list(ACTIONS)

        rng = np.random.default_rng(self.seed)
        S = self.grid.num_states()

        transitions: Dict[str, List[List[Transition]]] = {a: [list() for _ in range(S)] for a in self.actions}
        lt, mt = self.target_lm

        for s in range(S):
            l, m, q = self.grid.decode(s)

            if self.make_target_absorbing and (l == lt and m == mt and q == self.grid.k - 1):
                # absorbing only for pure target bin (optional)
                for a in self.actions:
                    transitions[a][s] = [Transition(s, 1.0, 1.0)]
                continue

            for a in self.actions:
                U = GATESET[a]
                counts: Dict[int, int] = {}
                for _ in range(self.samples_per_state):
                    r, th, ph = self.grid.sample_coords_in_cell(s, rng)
                    rho = rho_from_bloch(r, th, ph)

                    # apply U
                    rho2 = apply_unitary_rho(U, rho)

                    # apply noise channel if provided
                    if self.noise is not None:
                        rho2 = self.noise.apply(rho2)

                    # map to discrete
                    # compute approx bloch coords from rho2
                    # (we just estimate via Pauli traces)
                    X = np.array([[0,1],[1,0]], dtype=np.complex128)
                    Y = np.array([[0,-1j],[1j,0]], dtype=np.complex128)
                    Z = np.array([[1,0],[0,-1]], dtype=np.complex128)
                    rx = float(np.real(np.trace(rho2 @ X)))
                    ry = float(np.real(np.trace(rho2 @ Y)))
                    rz = float(np.real(np.trace(rho2 @ Z)))
                    rr = float(np.sqrt(rx*rx + ry*ry + rz*rz))
                    if rr < 1e-15:
                        th2, ph2 = 0.0, 0.0
                    else:
                        th2 = float(np.arccos(np.clip(rz/rr, -1, 1)))
                        ph2 = float(np.mod(np.arctan2(ry, rx), 2*np.pi))

                    s2 = self.grid.state_id_from_coords(rr, th2, ph2)
                    counts[s2] = counts.get(s2, 0) + 1

                out: List[Transition] = []
                denom = float(self.samples_per_state)
                for s2, c in counts.items():
                    p = c / denom
                    l2, m2, q2 = self.grid.decode(s2)
                    # reward per paper: if angles match target, reward = q2/k (purity bin fraction), else 0
                    rwd = (q2 / self.grid.k) if (l2 == lt and m2 == mt) else 0.0
                    out.append(Transition(s2, p, rwd))

                psum = sum(tr.p for tr in out)
                if psum <= 0:
                    out = [Transition(s, 1.0, 0.0)]
                else:
                    out = [Transition(tr.s2, tr.p / psum, tr.r) for tr in out]

                transitions[a][s] = out

        return MDP(num_states=S, actions=self.actions, transitions=transitions)

# ---------------------------
# Quaternion rollout-induced MDP (gate compilation)
# ---------------------------

@dataclass
class RolloutBuilderQuat:
    """
    Build an induced finite MDP for gate compilation by performing random rollouts
    and recording transitions between visited quaternion-cells.
    """
    grid: QuatGrid
    target_q: Quaternion
    eps_reward: float = 0.3
    num_rollouts: int = 2000
    rollout_len: int = 40
    seed: int = 0
    actions: List[str] = None
    include_I: bool = False  # typical compilation uses H/T; you can include I for debugging

    def build(self) -> MDP:
        if self.actions is None:
            self.actions = ["H", "T"] if not self.include_I else ["I", "H", "T"]

        rng = np.random.default_rng(self.seed)
        indexer = QuatIndexer()

        # Start from identity U = I, quaternion (1,0,0,0)
        U = np.eye(2, dtype=np.complex128)
        q0 = su2_to_quat(U)
        k0 = self.grid.key_from_quat(q0)
        s0 = indexer.get_or_add(k0)

        # counts[(s,a)][s2] += 1 and reward is deterministic from s2 (distance check)
        counts: dict[tuple[int, str], dict[int, int]] = {}

        def reward_for_quat(q: Quaternion) -> float:
            return 1.0 if quat_distance(q, self.target_q) < self.eps_reward else 0.0

        # perform random rollouts
        for _ in range(self.num_rollouts):
            U = np.eye(2, dtype=np.complex128)
            q = su2_to_quat(U)

            for _t in range(self.rollout_len):
                a = self.actions[int(rng.integers(0, len(self.actions)))]
                U = GATESET[a] @ U  # left multiply
                q2 = su2_to_quat(U)
                k1 = self.grid.key_from_quat(q)
                k2 = self.grid.key_from_quat(q2)
                s1 = indexer.get_or_add(k1)
                s2 = indexer.get_or_add(k2)

                key = (s1, a)
                if key not in counts:
                    counts[key] = {}
                counts[key][s2] = counts[key].get(s2, 0) + 1

                q = q2

        S = indexer.size()
        transitions: Dict[str, List[List[Transition]]] = {a: [list() for _ in range(S)] for a in self.actions}

        # finalize probabilities
        for (s1, a), mp in counts.items():
            total = float(sum(mp.values()))
            out: List[Transition] = []
            for s2, c in mp.items():
                p = c / total
                # reconstruct a representative quaternion for reward check is hard from (s2) alone,
                # so we approximate reward as "any transition landing in a cell that contains target is good".
                # Practical workaround: compute reward based on a canonical quaternion close to that cell center.
                # We'll instead mark reward using distance of target cell key itself.
                # -> Reward will also be applied during sequence extraction anyway.
                rwd = 0.0
                out.append(Transition(s2, p, rwd))
            transitions[a][s1] = out

        # For states where we never observed (s,a), add self-loop
        for a in self.actions:
            for s in range(S):
                if len(transitions[a][s]) == 0:
                    transitions[a][s] = [Transition(s, 1.0, 0.0)]

        return MDP(num_states=S, actions=self.actions, transitions=transitions)
