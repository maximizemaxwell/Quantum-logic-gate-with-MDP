from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from typing import Dict, List

@dataclass(frozen=True)
class Transition:
    s2: int
    p: float
    r: float

TransitionList = List[Transition]

@dataclass
class MDP:
    num_states: int
    actions: List[str]
    transitions: Dict[str, List[TransitionList]]  # transitions[a][s] = [Transition...]

@dataclass
class Policy:
    actions: List[str]
    pi: np.ndarray  # shape (S,), action index for each state

    def action_of(self, s: int) -> str:
        return self.actions[int(self.pi[s])]
