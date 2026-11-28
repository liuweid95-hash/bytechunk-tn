"""Reproducible 100-144 node Hard-Physics benchmark: bytechunk-tn vs cotengra."""

import json
import math
import time
from pathlib import Path

import cotengra as ctg

from bytechunk_tn import ByteChunkOptimizer


def make_sycamore_rqc_equation(rows=5, cols=5, depth=14):
    edge_id = 0

    def next_edge():
        nonlocal edge_id
        e = f"e{edge_id}"
        edge_id += 1
        return e

    cur_wire = {}
    inputs = []
    size_dict = {}
    for layer in range(depth):
        pattern = layer % 4
        pairs = []
        if pattern == 0:
            for r in range(rows):
                for c in range(0, cols - 1, 2):
                    pairs.append(((r, c), (r, c + 1)))
        elif pattern == 1:
            for r in range(rows):
                for c in range(1, cols - 1, 2):
                    pairs.append(((r, c), (r, c + 1)))
        elif pattern == 2:
            for r in range(0, rows - 1, 2):
                for c in range(cols):
                    pairs.append(((r, c), (r + 1, c)))
        else:
            for r in range(1, rows - 1, 2):
                for c in range(cols):
                    pairs.append(((r, c), (r + 1, c)))

        for qa, qb in pairs:
            legs = []
            if qa in cur_wire:
                legs.append(cur_wire[qa])
            if qb in cur_wire:
                legs.append(cur_wire[qb])
            ea_out, eb_out = next_edge(), next_edge()
            cur_wire[qa], cur_wire[qb] = ea_out, eb_out
            legs.extend([ea_out, eb_out])
            size_dict[ea_out] = 2
            size_dict[eb_out] = 2
            inputs.append(tuple(legs))

    final_dangling = set(cur_wire.values())
    cleaned_inputs = [tuple(e for e in legs if e not in final_dangling) for legs in inputs]
    cleaned_inputs = [x for x in cleaned_inputs if x]
    for e in final_dangling:
        size_dict.pop(e, None)
    return cleaned_inputs, (), size_dict


def build_suite():
    suite = []
    inp, out, _, sd = ctg.utils.lattice_equation([10, 10], d_min=2, d_max=2, seed=101)
    suite.append(("PEPS-2D-10x10", inp, out, sd))
    inp, out, _, sd = ctg.utils.lattice_equation([12, 12], d_min=2, d_max=2, seed=102)
    suite.append(("PEPS-2D-12x12", inp, out, sd))
    inp, out, _, sd = ctg.utils.rand_equation(100, reg=3, n_out=0, d_min=2, d_max=2, seed=103)
    suite.append(("QAOA-3Reg-100", inp, out, sd))
    inp, out, _, sd = ctg.utils.lattice_equation([5, 5, 5], d_min=2, d_max=2, seed=104)
    suite.append(("Lattice-3D-5x5x5", inp, out, sd))
    inp, out, sd = make_sycamore_rqc_equation(rows=5, cols=5, depth=14)
    suite.append((f"Sycamore-RQC-25q-d14({len(inp)}n)", inp, out, sd))
    return suite


def score_path(inp, out, sd, path):
    tree = ctg.ContractionTree.from_path(inp, out, sd, path=path)
    return round(math.log10(max(float(tree.total_flops()), 1.0)), 4), round(math.log2(max(float(tree.max_size()), 1.0)), 4)


def main():
    suite = build_suite()
    opt_ours = ByteChunkOptimizer()

    print(f"=== bytechunk-tn vs cotengra {ctg.__version__} (100-144 node Hard-Physics Suite) ===")
    rows = []
    tot_ours_fl, tot_ours_ms = 0.0, 0.0
    tot_ctg_fl, tot_ctg_ms = 0.0, 0.0

    for label, inp, out, sd in suite:
        inp_list = [tuple(x) for x in inp]
        out_tup = tuple(out)
        sd_copy = dict(sd)

        t0 = time.perf_counter()
        p_ours = opt_ours(inp_list, out_tup, sd_copy)
        ms_ours = round((time.perf_counter() - t0) * 1000.0, 2)
        lf_ours, ls_ours = score_path(inp_list, out_tup, sd_copy, p_ours)

        t0 = time.perf_counter()
        ctg_opt = ctg.HyperOptimizer(
            methods=["greedy"],
            max_repeats=32,
            reconf_opts={"subtree_size": 8},
            parallel=False,
            progbar=False,
        )
        tree_ctg = ctg_opt.search(inp_list, out_tup, sd_copy)
        ms_ctg = round((time.perf_counter() - t0) * 1000.0, 2)
        lf_ctg, ls_ctg = score_path(inp_list, out_tup, sd_copy, tree_ctg.get_path())

        tot_ours_fl += lf_ours
        tot_ours_ms += ms_ours
        tot_ctg_fl += lf_ctg
        tot_ctg_ms += ms_ctg

        rows.append({
            "label": label,
            "n_tensors": len(inp_list),
            "bytechunk_log10_flops": lf_ours,
            "bytechunk_log2_mem": ls_ours,
            "bytechunk_ms": ms_ours,
            "ctg_hyper_reconf_log10_flops": lf_ctg,
            "ctg_hyper_reconf_log2_mem": ls_ctg,
            "ctg_hyper_reconf_ms": ms_ctg,
        })
        print(
            f"  {label:<28} | bytechunk-tn: {lf_ours:.4f} (mem={ls_ours:.1f}, {ms_ours:7.1f} ms) "
            f"| ctg hyper+reconf: {lf_ctg:.4f} (mem={ls_ctg:.1f}, {ms_ctg:7.1f} ms)"
        )

    n = len(suite)
    print(
        f"\n  AVERAGE ({n} graphs)           | bytechunk-tn: {tot_ours_fl/n:.4f} ({tot_ours_ms:.1f} ms) "
        f"| ctg hyper+reconf: {tot_ctg_fl/n:.4f} ({tot_ctg_ms:.1f} ms) "
        f"| Speedup: {tot_ctg_ms/tot_ours_ms:.2f}x"
    )

    out_path = Path(__file__).resolve().parent / "hard_bench_results.json"
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
