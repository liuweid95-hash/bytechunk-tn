"""Unit & numerical equivalence tests for bytechunk-tn."""

import numpy as np
import opt_einsum as oe

from bytechunk_tn import ByteChunkOptimizer, find_contraction_path


def test_opt_einsum_numerical_equivalence_chain_and_open_legs():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((3, 4))
    b = rng.standard_normal((4, 5, 2))
    c = rng.standard_normal((5, 6))
    d = rng.standard_normal((6, 2, 3))

    eq = "ab,bce,cd,dea->"
    ref = np.einsum(eq, a, b, c, d)
    out = oe.contract(eq, a, b, c, d, optimize=ByteChunkOptimizer(greedy_trials=16))
    assert np.allclose(out, ref, atol=1e-10)

    # Open output legs + hyperedge (index 'b' appears 3 times)
    eq_hyper = "ab,bc,bd,cd->a"
    x0 = rng.standard_normal((4, 3))
    x1 = rng.standard_normal((3, 5))
    x2 = rng.standard_normal((3, 6))
    x3 = rng.standard_normal((5, 6))
    ref_h = np.einsum(eq_hyper, x0, x1, x2, x3)
    out_h = oe.contract(eq_hyper, x0, x1, x2, x3, optimize=ByteChunkOptimizer(greedy_trials=16))
    assert np.allclose(out_h, ref_h, atol=1e-10)


def test_2d_lattice_path_validity():
    # 4x4 grid (16 tensors)
    import cotengra as ctg

    inp, out, _, sd = ctg.utils.lattice_equation([4, 4], d_min=2, d_max=2, seed=7)
    path = find_contraction_path(inp, out, sd, greedy_trials=24)
    assert len(path) == len(inp) - 1

    # Verify via cotengra ContractionTree
    tree = ctg.ContractionTree.from_path(inp, out, sd, path=path)
    assert tree.total_flops() > 0


if __name__ == "__main__":
    test_opt_einsum_numerical_equivalence_chain_and_open_legs()
    test_2d_lattice_path_validity()
    print("All bytechunk-tn tests PASSED!")
