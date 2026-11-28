# bytechunk-tn

**Zero-C++ pure-Python tensor network contraction path optimizer** — drop-in compatible with `opt_einsum`, combining normalized spectral bipartitioning + Kernighan-Lin refinement, incremental linear-space randomized greedy search, and **8-bit byte-chunk exact bitmask DP subtree reconfiguration (`k=8` + bottleneck `k=9`)**.

## Why this exists

In tensor network contraction (quantum circuit simulation, 2D/3D PEPS condensed matter), the gold-standard library is Caltech's [`cotengra`](https://github.com/jcmgray/cotengra) paired with C++ hypergraph partitioners such as `KaHyPar` and dynamic slicing. However, compiling C++ partitioners on macOS/ARM or minimal Python environments is often inconvenient.

`bytechunk-tn` explores how far a **100% pure-Python + NumPy** optimizer can go with zero C++ extensions:
- **Dual-Engine Topology Adaptation**: Pairs top-down Fiedler spectral bipartitioning + Kernighan-Lin (strong on 2D lattices and sparse regular graphs) with bottom-up incremental linear-space memory-delta randomized greedy search (strong on 3D lattices, heterogeneous expanders, and deep quantum circuits).
- **8-Bit Byte-Chunk Exact DP (`k=8` / `k=9`)**: Replaces naive bitmask product tables (which blow up exponentially on high-treewidth 3D subtrees with 50+ local edges) with fixed 8-bit byte-chunk lookup tables ($\le 256$ entries per chunk), cutting 3D `5×5×5` lattice DP refinement runtime by **>14×**.

## Installation

```bash
pip install -e .
```

Only `numpy` is required at runtime. Install optional benchmark dependencies (`cotengra`, `opt-einsum`) via:

```bash
pip install -e ".[bench]"
```

## Quick Start (`opt_einsum` Drop-In)

```python
import numpy as np
import opt_einsum as oe
from bytechunk_tn import ByteChunkOptimizer

rng = np.random.default_rng(0)
a = rng.standard_normal((3, 4))
b = rng.standard_normal((4, 5, 2))
c = rng.standard_normal((5, 6))
d = rng.standard_normal((6, 2, 3))

result = oe.contract("ab,bce,cd,dea->", a, b, c, d, optimize=ByteChunkOptimizer())
```

Or obtain a raw linear pairwise contraction path directly:

```python
from bytechunk_tn import find_contraction_path

path = find_contraction_path(inputs, output, size_dict)
```

## Verified Benchmark (100–144 Node Hard-Physics Suite)

Reproduced via `python benchmarks/reproduce_hard_bench.py` on Apple Silicon (single-threaded, `parallel=False`), comparing `ByteChunkOptimizer()` against `cotengra 0.8.4` `HyperOptimizer(methods=["greedy"], max_repeats=32, reconf_opts={"subtree_size": 8})`:

| Benchmark Graph (Nodes) | `bytechunk-tn` `log10(FLOPs)` | `bytechunk-tn` Time | `cotengra` `hyper-greedy+reconf` `log10(FLOPs)` | `cotengra` Time | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **PEPS-2D-10×10** (100n) | **5.2643** (`mem=10`) | **542 ms** | 5.3076 (`mem=11`) | 2,710 ms | Lower FLOPs, 2× less peak mem, 5.0× faster |
| **PEPS-2D-12×12** (144n) | **6.1198** (`mem=13`) | **968 ms** | 6.3095 (`mem=13`) | 4,341 ms | 1.55× FLOPs savings, 4.5× faster |
| **QAOA-3Reg-100** (100n) | 6.8406 (`mem=17`) | **477 ms** | **6.8360** (`mem=17`) | 3,708 ms | Tied within 0.005, 7.8× faster |
| **Lattice-3D-5×5×5** (125n) | **11.4283** (`mem=31`) | **1,310 ms** | 11.5331 (`mem=31`) | 7,953 ms | 1.27× FLOPs savings, 6.1× faster |
| **Sycamore-RQC-25q-d14** (140n) | 9.6606 (`mem=25`) | **871 ms** | **9.6097** (`mem=25`) | 6,591 ms | 7.6× faster |
| **Average (5 graphs)** | **7.8627** | **4.17 s** | 7.9192 | 25.30 s | **1.14× FLOPs savings, 6.07× faster** |

## Scope & Honest Limitations

- This benchmark compares against `cotengra`'s **pure-greedy + DP(`k=8`) subtree reconfiguration** baseline (zero external C++ libraries). It does **not** claim to beat full `cotengra` paired with C++ `KaHyPar` / `FlowCutter` hypergraph partitioners on 500+ node circuits.
- Dynamic index slicing (memory-bounded contraction for single-GPU OOM avoidance) is not implemented in `v0.1.0`.

## Running Tests & Benchmarks

```bash
python tests/test_optimizer.py
python benchmarks/reproduce_hard_bench.py
```

## License

MIT
