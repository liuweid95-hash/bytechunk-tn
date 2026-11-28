"""Self-contained pure-Python tensor network contraction path optimizer.

Architecture:
1. Engine A (Top-Down Global Structure): Normalized Laplacian Fiedler bipartitioning
   refined with Kernighan-Lin boundary moves across balanced cut thresholds.
2. Engine B (Bottom-Up Asymmetric Absorption): Incremental neighbor-cached randomized
   greedy search using linear-space memory delta and max-parent absorption heuristics.
3. Two-Stage Byte-Chunk Exact DP Subtree Surgery:
   - Fixed 8-bit byte-chunk product lookup tables (<=256 entries per chunk) eliminate
     exponential lookup-table blowup on high-treewidth 3D lattices and circuits.
   - Stage 1: Global exact bitmask DP (k=8) across top spectral + greedy finalists.
   - Stage 2: Targeted bottleneck exact bitmask DP (k=9) on the top-N highest-FLOPs
     internal nodes of the winning contraction tree.

Drop-in compatible with `opt_einsum.contract(..., optimize=ByteChunkOptimizer())`.
"""

import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


def _compute_step_flops(legs_a: Set, legs_b: Set, size_dict: Dict) -> float:
    fl = 2.0
    for e in legs_a | legs_b:
        fl *= size_dict[e]
    return fl


# ---------------------------------------------------------------------------
# Engine A: Normalized Spectral Bipartition + Kernighan-Lin Refinement
# ---------------------------------------------------------------------------


def _kl_refine(W: np.ndarray, side: np.ndarray, min_size: int, max_size: int, max_passes: int = 6) -> np.ndarray:
    m = len(side)
    side = side.copy()
    for _ in range(max_passes):
        locked = np.zeros(m, dtype=bool)
        cur_side = side.copy()
        n_left = int(np.sum(cur_side == 0))

        best_gain_prefix = 0.0
        cum_gain = 0.0
        best_side = side.copy()

        for _step in range(min(m, 24)):
            best_u = -1
            best_gain = -1e18
            for u in range(m):
                if locked[u]:
                    continue
                if cur_side[u] == 0 and n_left <= min_size:
                    continue
                if cur_side[u] == 1 and (m - n_left) <= min_size:
                    continue
                if cur_side[u] == 0 and (m - n_left) >= max_size:
                    continue
                if cur_side[u] == 1 and n_left >= max_size:
                    continue
                same_mask = cur_side == cur_side[u]
                int_w = float(np.dot(W[u], same_mask))
                ext_w = float(np.dot(W[u], ~same_mask))
                gain = ext_w - int_w
                if gain > best_gain:
                    best_gain = gain
                    best_u = u
            if best_u == -1:
                break
            locked[best_u] = True
            cur_side[best_u] ^= 1
            n_left += 1 if cur_side[best_u] == 0 else -1
            cum_gain += best_gain
            if cum_gain > best_gain_prefix + 1e-9:
                best_gain_prefix = cum_gain
                best_side = cur_side.copy()

        if best_gain_prefix > 1e-9:
            side = best_side
        else:
            break
    return side


def _spectral_kl_split(node_ids: List[int], sets_map: Dict[int, Set], log_sizes: Dict, imbalance: float):
    m = len(node_ids)
    idx_to_local: Dict = {}
    for pos, nid in enumerate(node_ids):
        for k in sets_map[nid]:
            idx_to_local.setdefault(k, []).append(pos)

    W = np.zeros((m, m), dtype=np.float64)
    for k, locs in idx_to_local.items():
        if len(locs) > 1:
            w = log_sizes[k] / (len(locs) - 1)
            for a in range(len(locs)):
                for b in range(a + 1, len(locs)):
                    u, v = locs[a], locs[b]
                    W[u, v] += w
                    W[v, u] += w

    deg = W.sum(axis=1)
    inv_sqrt_d = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_norm = np.eye(m) - (W * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    _, eigvecs = np.linalg.eigh(L_norm)
    fiedler = eigvecs[:, 1] * inv_sqrt_d

    order = np.argsort(fiedler)
    min_sz = max(1, int(imbalance * m))
    max_sz = min(m - 1, int((1.0 - imbalance) * m))

    best_cut = m // 2
    best_cut_w = float("inf")
    for cut in range(min_sz, max_sz + 1):
        side_try = np.ones(m, dtype=np.int32)
        side_try[order[:cut]] = 0
        cut_w = float(W[side_try == 0][:, side_try == 1].sum())
        if cut_w < best_cut_w:
            best_cut_w = cut_w
            best_cut = cut

    side = np.ones(m, dtype=np.int32)
    side[order[:best_cut]] = 0
    side = _kl_refine(W, side, min_sz, max_sz)

    left_ids = [node_ids[i] for i in range(m) if side[i] == 0]
    right_ids = [node_ids[i] for i in range(m) if side[i] == 1]
    if not left_ids or not right_ids:
        mid = m // 2
        left_ids, right_ids = node_ids[:mid], node_ids[mid:]
    return left_ids, right_ids


def _build_spectral_tree(in_sets: List[Set], out_set: Set, log_sizes: Dict, size_dict: Dict, imbalance: float):
    global_idx_count: Dict = {}
    for s in in_sets:
        for e in s:
            global_idx_count[e] = global_idx_count.get(e, 0) + 1
    for e in out_set:
        global_idx_count[e] = global_idx_count.get(e, 0) + 1

    nodes = {i: {"left": None, "right": None, "legs": set(s), "flops": 0.0} for i, s in enumerate(in_sets)}
    sets_map = {i: set(s) for i, s in enumerate(in_sets)}
    next_id = [len(in_sets)]

    def recurse(node_ids: List[int]) -> int:
        if len(node_ids) == 1:
            return node_ids[0]
        if len(node_ids) <= 5:
            active = list(node_ids)
            while len(active) > 1:
                best_sc = float("inf")
                best_ij = (0, 1)
                for i in range(len(active)):
                    sa = nodes[active[i]]["legs"]
                    la = sum(log_sizes[e] for e in sa)
                    for j in range(i + 1, len(active)):
                        sb = nodes[active[j]]["legs"]
                        shared = sa & sb
                        if not shared:
                            continue
                        new_legs = (sa | sb) - {e for e in shared if global_idx_count[e] == 2}
                        sc = sum(log_sizes[e] for e in new_legs) - 0.5 * (la + sum(log_sizes[e] for e in sb))
                        if sc < best_sc:
                            best_sc = sc
                            best_ij = (i, j)
                lo, hi = best_ij
                ia, ib = active[lo], active[hi]
                sa, sb = nodes[ia]["legs"], nodes[ib]["legs"]
                shared = sa & sb
                fl = _compute_step_flops(sa, sb, size_dict)
                new_legs = (sa | sb) - {e for e in shared if global_idx_count[e] == 2}
                for e in shared:
                    global_idx_count[e] -= 1
                nid = next_id[0]
                next_id[0] += 1
                nodes[nid] = {"left": ia, "right": ib, "legs": new_legs, "flops": fl}
                active.pop(hi)
                active.pop(lo)
                active.append(nid)
            return active[0]

        left_ids, right_ids = _spectral_kl_split(node_ids, sets_map, log_sizes, imbalance=imbalance)
        idl = recurse(left_ids)
        idr = recurse(right_ids)
        sa, sb = nodes[idl]["legs"], nodes[idr]["legs"]
        shared = sa & sb
        fl = _compute_step_flops(sa, sb, size_dict)
        new_legs = (sa | sb) - {e for e in shared if global_idx_count[e] == 2}
        for e in shared:
            global_idx_count[e] -= 1
        nid = next_id[0]
        next_id[0] += 1
        nodes[nid] = {"left": idl, "right": idr, "legs": new_legs, "flops": fl}
        return nid

    root_id = recurse(list(range(len(in_sets))))
    return root_id, nodes, next_id[0]


# ---------------------------------------------------------------------------
# Engine B: Incremental Linear-Space & Max-Parent Multi-Trial Greedy
# ---------------------------------------------------------------------------


def _build_fast_greedy_tree(
    in_sets: List[Set],
    out_set: Set,
    log_sizes: Dict,
    size_dict: Dict,
    rng: random.Random,
    mode: int,
    temp: float,
    alpha: float,
    beta: float,
):
    n = len(in_sets)
    idx_count: Dict = {}
    for s in in_sets:
        for e in s:
            idx_count[e] = idx_count.get(e, 0) + 1
    for e in out_set:
        idx_count[e] = idx_count.get(e, 0) + 1

    nodes = {}
    active = set(range(n))
    edge_to_nodes: Dict = {}
    node_log: Dict[int, float] = {}

    for i, s in enumerate(in_sets):
        fs = frozenset(s)
        lg = sum(log_sizes[e] for e in fs)
        nodes[i] = {"left": None, "right": None, "legs": set(fs), "flops": 0.0}
        node_log[i] = lg
        for e in fs:
            edge_to_nodes.setdefault(e, set()).add(i)

    def score_pair(u: int, v: int) -> float:
        sa = nodes[u]["legs"]
        sb = nodes[v]["legs"]
        shared = sa & sb
        union = sa | sb
        new_log = 0.0
        union_log = 0.0
        for e in union:
            le = log_sizes[e]
            union_log += le
            if e not in shared or idx_count[e] > 2:
                new_log += le

        la, lb = node_log[u], node_log[v]
        if mode == 0:
            new_sz = 2.0 ** min(new_log, 60.0)
            s_a = 2.0 ** min(la, 60.0)
            s_b = 2.0 ** min(lb, 60.0)
            raw = new_sz - alpha * (s_a + s_b)
            if beta > 0.0:
                raw += beta * (2.0 ** min(union_log, 60.0))
            sc = math.log2(raw + 1.0) if raw >= 0.0 else -math.log2(-raw + 1.0)
        elif mode == 1:
            hi_l = la if la >= lb else lb
            lo_l = lb if la >= lb else la
            sc = new_log - alpha * hi_l - beta * lo_l
        else:
            sc = (1.0 - beta) * new_log + beta * union_log - alpha * (la + lb)

        if temp > 0.0:
            r = max(rng.random(), 1e-12)
            sc += -temp * math.log(-math.log(r))
        return sc

    pair_scores: Dict[Tuple[int, int], float] = {}
    for nset in edge_to_nodes.values():
        if len(nset) > 1:
            nlist = list(nset)
            m = len(nlist)
            for a in range(m):
                ua = nlist[a]
                for b in range(a + 1, m):
                    ub = nlist[b]
                    key = (ua, ub) if ua < ub else (ub, ua)
                    if key not in pair_scores:
                        pair_scores[key] = score_pair(key[0], key[1])

    next_id = n
    total_flops = 0.0

    while len(active) > 1:
        if pair_scores:
            u, v = min(pair_scores, key=pair_scores.get)
        else:
            smallest = sorted(active, key=lambda x: node_log[x])
            u, v = smallest[0], smallest[1]

        sa, sb = nodes[u]["legs"], nodes[v]["legs"]
        shared = sa & sb
        union = sa | sb
        step_fl = _compute_step_flops(sa, sb, size_dict)
        total_flops += step_fl

        new_legs = {e for e in union if e not in shared or idx_count[e] > 2}

        active.remove(u)
        active.remove(v)
        for e in sa:
            edge_to_nodes[e].discard(u)
        for e in sb:
            edge_to_nodes[e].discard(v)
        for e in shared:
            idx_count[e] -= 1

        to_del = [k for k in pair_scores if k[0] == u or k[1] == u or k[0] == v or k[1] == v]
        for k in to_del:
            del pair_scores[k]

        nid = next_id
        next_id += 1
        nodes[nid] = {"left": u, "right": v, "legs": new_legs, "flops": step_fl}
        node_log[nid] = sum(log_sizes[e] for e in new_legs)
        active.add(nid)
        for e in new_legs:
            edge_to_nodes.setdefault(e, set()).add(nid)

        new_neighbors = set()
        for e in new_legs:
            for nb in edge_to_nodes[e]:
                if nb != nid:
                    new_neighbors.add(nb)
        for nb in new_neighbors:
            key = (nb, nid) if nb < nid else (nid, nb)
            pair_scores[key] = score_pair(key[0], key[1])

        for e in shared:
            if idx_count[e] == 2:
                rem = list(edge_to_nodes[e])
                if len(rem) == 2:
                    a, b = rem[0], rem[1]
                    key = (a, b) if a < b else (b, a)
                    pair_scores[key] = score_pair(key[0], key[1])

    root_id = next(iter(active))
    return root_id, nodes, next_id, total_flops


# ---------------------------------------------------------------------------
# Fixed 8-Bit Byte-Chunk Exact Bitmask DP Subtree Reconfiguration
# ---------------------------------------------------------------------------


def _extract_subtree(root_id: int, nodes: Dict, max_leaves: int = 8, by_size: bool = False):
    if nodes[root_id]["left"] is None:
        return None
    frontier = [nodes[root_id]["left"], nodes[root_id]["right"]]
    internal = [root_id]

    while len(frontier) < max_leaves:
        best_idx = -1
        best_prio = -1.0
        for idx, nid in enumerate(frontier):
            if nodes[nid]["left"] is not None:
                if by_size:
                    prio = len(nodes[nid]["legs"]) * 1e6 + nodes[nid]["flops"]
                else:
                    prio = nodes[nid]["flops"] + 1e-6 * len(nodes[nid]["legs"])
                if prio > best_prio:
                    best_prio = prio
                    best_idx = idx
        if best_idx == -1:
            break
        expand_id = frontier.pop(best_idx)
        internal.append(expand_id)
        frontier.append(nodes[expand_id]["left"])
        frontier.append(nodes[expand_id]["right"])

    if len(frontier) < 3:
        return None
    old_flops = sum(nodes[nid]["flops"] for nid in internal)
    return frontier, internal, old_flops


def _make_bytechunk_flops_fn(e_dims: List[float]):
    n_e = len(e_dims)
    tables = []
    for start in range(0, n_e, 8):
        chunk = e_dims[start:start + 8]
        cb = len(chunk)
        tbl = [1.0] * (1 << cb)
        for m in range(1, 1 << cb):
            lsb = m & -m
            tbl[m] = tbl[m ^ lsb] * chunk[lsb.bit_length() - 1]
        tables.append(tbl)

    nc = len(tables)
    if nc == 0:
        return lambda um: 2.0
    if nc == 1:
        t0 = tables[0]
        return lambda um: 2.0 * t0[um]
    if nc == 2:
        t0, t1 = tables
        return lambda um: 2.0 * t0[um & 255] * t1[um >> 8]
    if nc == 3:
        t0, t1, t2 = tables
        return lambda um: 2.0 * t0[um & 255] * t1[(um >> 8) & 255] * t2[um >> 16]
    if nc == 4:
        t0, t1, t2, t3 = tables
        return lambda um: 2.0 * t0[um & 255] * t1[(um >> 8) & 255] * t2[(um >> 16) & 255] * t3[um >> 24]
    if nc == 5:
        t0, t1, t2, t3, t4 = tables
        return lambda um: (
            2.0 * t0[um & 255] * t1[(um >> 8) & 255] * t2[(um >> 16) & 255]
            * t3[(um >> 24) & 255] * t4[um >> 32]
        )
    if nc == 6:
        t0, t1, t2, t3, t4, t5 = tables
        return lambda um: (
            2.0 * t0[um & 255] * t1[(um >> 8) & 255] * t2[(um >> 16) & 255]
            * t3[(um >> 24) & 255] * t4[(um >> 32) & 255] * t5[um >> 40]
        )

    def mask_flops(um: int) -> float:
        p = 2.0
        for tbl in tables:
            p *= tbl[um & 255]
            um >>= 8
        return p

    return mask_flops


def _exact_dp_subtree_bytechunk(leaves: List[int], root_legs: Set, nodes: Dict, size_dict: Dict):
    k = len(leaves)
    leaf_legs = [nodes[nid]["legs"] for nid in leaves]

    all_edges_set = set(root_legs)
    for s in leaf_legs:
        all_edges_set.update(s)
    edge_list = list(all_edges_set)
    e_to_bit = {e: idx for idx, e in enumerate(edge_list)}
    e_dims = [float(size_dict[e]) for e in edge_list]

    mask_flops = _make_bytechunk_flops_fn(e_dims)

    leaf_emasks = []
    for s in leaf_legs:
        bm = 0
        for e in s:
            bm |= 1 << e_to_bit[e]
        leaf_emasks.append(bm)
    root_emask = 0
    for e in root_legs:
        root_emask |= 1 << e_to_bit[e]

    full_mask = (1 << k) - 1
    union_emask = [0] * (1 << k)
    for m in range(1, 1 << k):
        lsb = m & -m
        union_emask[m] = union_emask[m ^ lsb] | leaf_emasks[lsb.bit_length() - 1]

    surv_emask = [0] * (1 << k)
    for m in range(1, 1 << k):
        comp = full_mask ^ m
        surv_emask[m] = union_emask[m] & (root_emask | union_emask[comp])

    dp_cost = [float("inf")] * (1 << k)
    dp_split = [None] * (1 << k)
    for i in range(k):
        dp_cost[1 << i] = 0.0

    for m in range(1, 1 << k):
        if m & (m - 1) == 0:
            continue
        lsb = m & -m
        sub = (m - 1) & m
        best_c = float("inf")
        best_s = None
        while sub > 0:
            if sub & lsb:
                other = m ^ sub
                c_prev = dp_cost[sub] + dp_cost[other]
                if c_prev < best_c:
                    step_fl = mask_flops(surv_emask[sub] | surv_emask[other])
                    c = c_prev + step_fl
                    if c < best_c:
                        best_c = c
                        best_s = (sub, other, step_fl)
            sub = (sub - 1) & m
        dp_cost[m] = best_c
        dp_split[m] = best_s

    return dp_cost[full_mask], dp_split, surv_emask, edge_list


def _emask_to_set(bm: int, edge_list: List) -> Set:
    res = set()
    while bm:
        lsb = bm & -bm
        res.add(edge_list[lsb.bit_length() - 1])
        bm ^= lsb
    return res


def _rebuild_dp_fast(mask, leaves, dp_split, surv_emask, edge_list, nodes, next_id, root_id=None):
    if mask & (mask - 1) == 0:
        return leaves[mask.bit_length() - 1], next_id
    sub, other, step_fl = dp_split[mask]
    id_l, next_id = _rebuild_dp_fast(sub, leaves, dp_split, surv_emask, edge_list, nodes, next_id)
    id_r, next_id = _rebuild_dp_fast(other, leaves, dp_split, surv_emask, edge_list, nodes, next_id)
    nid = root_id if root_id is not None else next_id
    if root_id is None:
        next_id += 1
    nodes[nid] = {
        "left": id_l,
        "right": id_r,
        "legs": _emask_to_set(surv_emask[mask], edge_list),
        "flops": step_fl,
    }
    return nid, next_id


def subtree_reconfigure_bytechunk(
    root_id: int,
    nodes: Dict,
    next_id: int,
    size_dict: Dict,
    max_leaves: int = 8,
    sweeps: int = 5,
    top_n: Optional[int] = None,
):
    for sw in range(sweeps):
        internals = []
        stack = [root_id]
        while stack:
            u = stack.pop()
            if nodes[u]["left"] is not None:
                internals.append(u)
                stack.append(nodes[u]["left"])
                stack.append(nodes[u]["right"])
        internals.sort(key=lambda u: nodes[u]["flops"], reverse=True)
        if top_n is not None:
            internals = internals[:top_n]

        improved = False
        visited_dead = set()
        by_size = (sw % 2 == 1)
        for u in internals:
            if u in visited_dead or u not in nodes or nodes[u]["left"] is None:
                continue
            ext = _extract_subtree(u, nodes, max_leaves=max_leaves, by_size=by_size)
            if ext is None:
                continue
            leaves, old_internals, old_flops = ext
            new_flops, dp_split, surv_emask, edge_list = _exact_dp_subtree_bytechunk(
                leaves, nodes[u]["legs"], nodes, size_dict
            )
            if new_flops < old_flops * (1.0 - 1e-9):
                for old_n in old_internals:
                    if old_n != u:
                        visited_dead.add(old_n)
                        nodes.pop(old_n, None)
                _, next_id = _rebuild_dp_fast(
                    (1 << len(leaves)) - 1, leaves, dp_split, surv_emask, edge_list, nodes, next_id, root_id=u
                )
                improved = True
        if not improved and sw >= 1:
            break
    return root_id, nodes, next_id


def tree_to_linear_path(root_id: int, nodes: Dict, n_inputs: int) -> List[Tuple[int, int]]:
    merges = []

    def postorder(u: int):
        l = nodes[u]["left"]
        if l is None:
            return
        r = nodes[u]["right"]
        postorder(l)
        postorder(r)
        merges.append((l, r, u))

    postorder(root_id)
    active = list(range(n_inputs))
    linear_path: List[Tuple[int, int]] = []
    for a, b, new_id in merges:
        pa = active.index(a)
        pb = active.index(b)
        lo, hi = (pa, pb) if pa < pb else (pb, pa)
        active.pop(hi)
        active.pop(lo)
        active.append(new_id)
        linear_path.append((lo, hi))
    return linear_path


# ---------------------------------------------------------------------------
# Public API & opt_einsum-Compatible Callable Optimizer
# ---------------------------------------------------------------------------


def find_contraction_path(
    inputs: Sequence[Iterable],
    output: Iterable,
    size_dict: Dict,
    *,
    greedy_trials: int = 96,
    spectral_imbalances: Tuple[float, ...] = (0.30, 0.34, 0.38, 0.45),
    dp_leaves: int = 8,
    bottleneck_dp9_nodes: int = 12,
    seed: int = 202605,
) -> List[Tuple[int, int]]:
    """Compute a low-FLOPs pairwise linear contraction path for a tensor network.

    Args:
        inputs: Sequence of index iterables, one per input tensor.
        output: Iterable of output (open) indices.
        size_dict: Mapping from index label to integer dimension.
        greedy_trials: Number of randomized linear-space greedy trials (default 96).
        spectral_imbalances: Imbalance thresholds for Fiedler+KL bipartitioning.
        dp_leaves: Subtree leaf budget for global exact DP refinement (default 8).
        bottleneck_dp9_nodes: Number of highest-FLOPs nodes refined with DP(k=9).
        seed: Deterministic random seed.

    Returns:
        Standard pairwise linear contraction path `list[tuple[int, int]]`.
    """
    n = len(inputs)
    if n <= 1:
        return []
    if n == 2:
        return [(0, 1)]

    log_sizes = {k: math.log2(max(v, 1)) for k, v in size_dict.items()}
    out_set = set(output)
    in_sets = [set(s) for s in inputs]
    rng = random.Random(seed)

    # Engine A: Fast Spectral Bipartition + KL
    spectral_pool = []
    if n >= 6:
        for imb in spectral_imbalances:
            r_id, nds, nid = _build_spectral_tree(in_sets, out_set, log_sizes, size_dict, imb)
            tot = sum(v["flops"] for v in nds.values())
            spectral_pool.append((tot, r_id, nds, nid))
        spectral_pool.sort(key=lambda x: x[0])

    # Engine B: Incremental Linear-Space & Max-Parent Multi-Trial Greedy
    base_configs = [
        (0, 0.0, 1.0, 0.0),
        (0, 0.0, 0.5, 0.0),
        (0, 0.0, 1.0, 0.05),
        (0, 0.0, 0.8, 0.02),
        (1, 0.0, 1.0, 0.25),
        (1, 0.0, 1.0, 0.5),
        (1, 0.0, 0.9, 0.1),
        (2, 0.0, 0.5, 0.2),
    ]
    configs = list(base_configs[:greedy_trials])
    rem = max(0, greedy_trials - len(configs))
    n_m0 = int(rem * 0.60)
    n_m1 = int(rem * 0.30)
    n_m2 = rem - n_m0 - n_m1
    for _ in range(n_m0):
        configs.append((0, rng.uniform(0.05, 1.8), rng.uniform(0.3, 1.5), rng.choice([0.0, 0.0, 0.01, 0.05])))
    for _ in range(n_m1):
        configs.append((1, rng.uniform(0.05, 1.2), rng.uniform(0.7, 1.3), rng.uniform(0.0, 0.6)))
    for _ in range(n_m2):
        configs.append((2, rng.uniform(0.05, 0.9), rng.uniform(0.4, 0.9), rng.uniform(0.0, 0.4)))

    greedy_pool = []
    for mode, temp, alpha, beta in configs:
        r_id, nds, nid, tot = _build_fast_greedy_tree(
            in_sets, out_set, log_sizes, size_dict, rng, mode, temp, alpha, beta
        )
        greedy_pool.append((tot, r_id, nds, nid))
    greedy_pool.sort(key=lambda x: x[0])

    # Stage 1: Byte-chunk exact DP(k=dp_leaves) on top spectral + greedy finalists
    finalists = spectral_pool[:2] + greedy_pool[:3]
    best_tree = None
    best_flops = float("inf")
    for _, r_id, nds, nid in finalists:
        r_id, nds, nid = subtree_reconfigure_bytechunk(
            r_id, nds, nid, size_dict, max_leaves=dp_leaves, sweeps=5
        )
        tot = sum(v["flops"] for v in nds.values())
        if tot < best_flops:
            best_flops = tot
            best_tree = (r_id, nds, nid)

    # Stage 2: Bottleneck DP(k=9) finisher on the winning tree
    r_id, nds, nid = best_tree
    if bottleneck_dp9_nodes > 0 and n >= 10:
        r_id, nds, nid = subtree_reconfigure_bytechunk(
            r_id, nds, nid, size_dict, max_leaves=9, sweeps=2, top_n=bottleneck_dp9_nodes
        )

    return tree_to_linear_path(r_id, nds, n)


try:
    from opt_einsum.paths import PathOptimizer as _BaseOptimizer
except ImportError:  # pragma: no cover
    _BaseOptimizer = object


class ByteChunkOptimizer(_BaseOptimizer):
    """Drop-in `opt_einsum`-compatible contraction path optimizer.

    Example:
        >>> import opt_einsum as oe
        >>> from bytechunk_tn import ByteChunkOptimizer
        >>> path, info = oe.contract_path(eq, *arrays, optimize=ByteChunkOptimizer())
    """

    def __init__(
        self,
        greedy_trials: int = 96,
        spectral_imbalances: Tuple[float, ...] = (0.30, 0.34, 0.38, 0.45),
        dp_leaves: int = 8,
        bottleneck_dp9_nodes: int = 12,
        seed: int = 202605,
    ):
        self.greedy_trials = greedy_trials
        self.spectral_imbalances = spectral_imbalances
        self.dp_leaves = dp_leaves
        self.bottleneck_dp9_nodes = bottleneck_dp9_nodes
        self.seed = seed

    def __call__(self, inputs, output, size_dict, memory_limit=None):
        return find_contraction_path(
            inputs,
            output,
            size_dict,
            greedy_trials=self.greedy_trials,
            spectral_imbalances=self.spectral_imbalances,
            dp_leaves=self.dp_leaves,
            bottleneck_dp9_nodes=self.bottleneck_dp9_nodes,
            seed=self.seed,
        )
