import numpy as np

from qmdp_synth.gates import GATESET, su2_to_quat, quat_distance, Quaternion
from qmdp_synth.discretize import QuatGrid, QuatIndexer
from qmdp_synth.mdp import RolloutBuilderQuat, PolicyIteration
from qmdp_synth.synth import ExtractorQuat

def apply_seq_U(seq):
    U = np.eye(2, dtype=np.complex128)
    for a in seq:
        U = GATESET[a] @ U
    return U

def main():
    k = 18                 # quaternion binning (bigger -> more states)
    eps_reward = 0.30
    seed = 123
    gamma = 0.99

    # create a random-ish target by a known sequence (demo)
    true_seq = ["H", "T", "H", "T", "T", "H", "T"]
    U_target = apply_seq_U(true_seq)
    q_target = su2_to_quat(U_target)

    grid = QuatGrid(k=k)

    builder = RolloutBuilderQuat(
        grid=grid,
        target_q=q_target,
        eps_reward=eps_reward,
        num_rollouts=4000,
        rollout_len=45,
        seed=seed,
        include_I=False,
    )
    mdp = builder.build()
    print(f"[setup] induced num_states={mdp.num_states}, actions={mdp.actions}")

    # Policy iteration
    policy = PolicyIteration(gamma=gamma, eval_tol=1e-10).solve(mdp)
    print("[dp] policy iteration done")

    # IMPORTANT: we need the same indexer mapping for extraction.
    # In this simple demo, we rebuild it by replaying builder rollouts is annoying.
    # So we reconstruct an indexer from keys in builder.grid by re-rolling a smaller set:
    # Practical approach: keep the indexer inside builder in production.
    #
    # For demo simplicity, we'll approximate by redoing rollouts but also capturing keys:
    indexer = QuatIndexer()
    # force-add identity
    indexer.get_or_add(grid.key_from_quat(Quaternion(1,0,0,0)))

    rng = np.random.default_rng(seed)
    U = np.eye(2, dtype=np.complex128)
    for _ in range(5000):
        U = np.eye(2, dtype=np.complex128)
        for _t in range(45):
            a = mdp.actions[int(rng.integers(0, len(mdp.actions)))]
            U = GATESET[a] @ U
            indexer.get_or_add(grid.key_from_quat(su2_to_quat(U)))

    extractor = ExtractorQuat(
        grid=grid,
        policy=policy,
        indexer=indexer,
        target_q=q_target,
        eps_reward=eps_reward,
        max_len=80,
        num_rollouts=150,
        seed=seed + 9,
    )
    seq = extractor.extract()

    if seq is None:
        print("[extract] failed")
        return

    U_found = apply_seq_U(seq)
    q_found = su2_to_quat(U_found)
    dist = quat_distance(q_found, q_target)

    print(f"[extract] found_len={len(seq)} seq={seq}")
    print(f"[quality] quat_distance(found, target)={dist:.6f} (threshold eps={eps_reward})")
    print(f"[compare] true_seq_len={len(true_seq)}")

if __name__ == "__main__":
    main()
