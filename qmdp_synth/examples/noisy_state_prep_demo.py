import numpy as np

from qmdp_synth.discretize import MixedGrid
from qmdp_synth.bloch import rho_from_bloch
from qmdp_synth.gates import GATESET, apply_unitary_rho
from qmdp_synth.noise import amplitude_damping, dephasing, compose_channels
from qmdp_synth.mdp import MonteCarloBuilderMixed, PolicyIteration
from qmdp_synth.synth import ExtractorMixed, fidelity_mixed

def apply_seq_rho(seq, rho, noise=None):
    for a in seq:
        rho = apply_unitary_rho(GATESET[a], rho)
        if noise is not None:
            rho = noise.apply(rho)
    return rho

def main():
    k = 10
    samples_per_state = 800
    gamma = 0.99
    seed = 7

    grid = MixedGrid(k=k)

    # noise (demo): amplitude damping + dephasing
    ch = compose_channels(amplitude_damping(0.05), dephasing(0.02))

    # start near |0> but mixed a bit
    rho0 = rho_from_bloch(r=0.9, theta=0.0, phi=0.0)

    # build a target *angle* by a short sequence on a pure reference, then use its (l,m)
    true_seq = ["H", "T", "H", "T", "H"]
    rho_target_ref = apply_seq_rho(true_seq, rho_from_bloch(1.0, 0.0, 0.0), noise=None)

    # compute target_lm from rho_target_ref (by Pauli traces)
    X = np.array([[0,1],[1,0]], dtype=np.complex128)
    Y = np.array([[0,-1j],[1j,0]], dtype=np.complex128)
    Z = np.array([[1,0],[0,-1]], dtype=np.complex128)
    rx = float(np.real(np.trace(rho_target_ref @ X)))
    ry = float(np.real(np.trace(rho_target_ref @ Y)))
    rz = float(np.real(np.trace(rho_target_ref @ Z)))
    rr = float((rx*rx + ry*ry + rz*rz) ** 0.5)
    th = float(np.arccos(np.clip(rz/rr, -1, 1))) if rr > 1e-12 else 0.0
    ph = float(np.mod(np.arctan2(ry, rx), 2*np.pi)) if rr > 1e-12 else 0.0

    # pick (lt,mt) ignoring q
    sid_tmp = grid.state_id_from_coords(rr, th, ph)
    lt, mt, _ = grid.decode(sid_tmp)

    print(f"[setup] num_states={grid.num_states()}, target_lm={(lt,mt)} true_seq_len={len(true_seq)}")

    mdp = MonteCarloBuilderMixed(
        grid=grid,
        samples_per_state=samples_per_state,
        target_lm=(lt, mt),
        seed=seed,
        noise=ch,
        make_target_absorbing=False,
    ).build()
    print("[mdp] built")

    policy = PolicyIteration(gamma=gamma, eval_tol=1e-10).solve(mdp)
    print("[dp] policy iteration done")

    seq = ExtractorMixed(
        grid=grid,
        policy=policy,
        target_lm=(lt, mt),
        max_len=120,
        num_rollouts=120,
        reshuffle=True,
        seed=seed + 9,
        noise=ch,
    ).extract(rho0)

    if seq is None:
        print("[extract] failed")
        return

    rho_found = apply_seq_rho(seq, rho0, noise=ch)
    # compare to "noisy target" = apply true sequence under noise from rho0
    rho_target_noisy = apply_seq_rho(true_seq, rho0, noise=ch)
    F = fidelity_mixed(rho_found, rho_target_noisy)

    print(f"[extract] found_len={len(seq)} seq={seq}")
    print(f"[quality] fidelity(found, noisy_target_true_seq)={F:.6f}")

if __name__ == "__main__":
    main()
