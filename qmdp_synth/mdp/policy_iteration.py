from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .types import MDP, Policy

@dataclass
class PolicyIteration:
    gamma: float = 0.99
    eval_tol: float = 1e-10
    max_eval_iters: int = 20000

    def solve(self, mdp: MDP, init_policy: np.ndarray | None = None) -> Policy:
        S = mdp.num_states
        A = len(mdp.actions)

        if init_policy is None:
            pi = np.zeros(S, dtype=np.int64)
        else:
            pi = init_policy.astype(np.int64, copy=True)

        V = np.zeros(S, dtype=np.float64)

        stable = False
        while not stable:
            # ---- policy evaluation (iterative) ----
            for _ in range(self.max_eval_iters):
                delta = 0.0
                V_new = V.copy()

                for s in range(S):
                    a_idx = int(pi[s])
                    a = mdp.actions[a_idx]
                    v = 0.0
                    for tr in mdp.transitions[a][s]:
                        v += tr.p * (tr.r + self.gamma * V[tr.s2])
                    V_new[s] = v
                    delta = max(delta, abs(V_new[s] - V[s]))

                V = V_new
                if delta < self.eval_tol:
                    break

            # ---- policy improvement ----
            stable = True
            for s in range(S):
                old = int(pi[s])
                best = old
                q_best = -1e300

                for a_idx, a in enumerate(mdp.actions):
                    q = 0.0
                    for tr in mdp.transitions[a][s]:
                        q += tr.p * (tr.r + self.gamma * V[tr.s2])
                    if q > q_best + 1e-15:
                        q_best = q
                        best = a_idx

                if best != old:
                    pi[s] = best
                    stable = False

        return Policy(actions=mdp.actions, pi=pi)
