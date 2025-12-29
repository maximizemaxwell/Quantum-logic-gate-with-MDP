import numpy as np

from qmdp_synth.discretize import PureGrid
from qmdp_synth.bloch import fidelity_pure
from qmdp_synth.gates import GATESET, apply_unitary_state
from qmdp_synth.mdp import MonteCarloBuilderPure, PolicyIteration
from qmdp_synth.synth import ExtractorPure

def apply_seq(seq, psi):
    for a in seq:
        psi = apply_unitary_state(GATESET[a], psi)
    return psi

def main():
    k = 10
    samples_per_state = 600
    gamma = 0.99
    seed = 42

    grid = PureGrid(k=k)
    psi0 = np.array([1.0 + 0j, 0.0 + 0j], dtype=np.complex128)

    # create a target state by a known sequence (demo)
    true_seq = ["H", "T", "H", "T", "H"]
    psi_target = apply_seq(true_seq, psi0)

    # map target to discrete cell
    th, ph = (lambda p: __import__("qmdp_synth").bloch.angles_from_psi(p))(psi_target)
    target_sid = grid.state_id_from_angles(th, ph)

    print(f"[setup] num_states={grid.num_states()}, target_sid={target_sid}, true_seq_len={len(true_seq)}")

    mdp = MonteCarloBuilderPure(
        grid=grid,
        samples_per_state=samples_per_state,
        target_sid=target_sid,
        seed=seed,
        make_target_absorbing=True,
    ).build()
    print("[mdp] built")

    policy = PolicyIteration(gamma=gamma, eval_tol=1e-10).solve(mdp)
    print("[dp] policy iteration done")

    seq = ExtractorPure(
        grid=grid,
        policy=policy,
        target_sid=target_sid,
        max_len=80,
        num_rollouts=150,
        reshuffle=True,
        seed=seed + 7,
    ).extract(psi0)

    if seq is None:
        print("[extract] failed")
        return

    psi_found = apply_seq(seq, psi0)
    F = fidelity_pure(psi_found, psi_target)
    print(f"[extract] found_len={len(seq)} seq={seq}")
    print(f"[quality] fidelity={F:.6f}")

if __name__ == "__main__":
    main()
