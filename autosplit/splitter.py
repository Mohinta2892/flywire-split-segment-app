"""Cut one chunkedgraph root into two large pieces. See README.md."""
import csv, json, time
import numpy as np, networkx as nx
import scipy.sparse as sp
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh

MIN_SMALLER_SIDE, MAX_MISSING = 0.10, 0.01  # preview pass criteria, fractions of L2 nodes and supervoxels
MIN_L2 = 10  # too few nodes to choose terminals
BAD_TERMINAL, RETRIES = "Invalid vertex index", 3  # server error when a terminal supervoxel is missing from its cut graph
OVERLAP = "irreparably overlap"  # server error when paths joining one side's terminals cross the other side's paths
BITS, CHUNK_VOXELS, NM_PER_VOXEL = 7, 256, 8  # NGC defaults, used only when the chunkedgraph doesn't report its geometry
REACH = 4  # L2 hops followed along each arm of a junction to see where it heads
STRAIGHT = 0.5  # how straight two arms must be to count as one neurite passing through (within about 60 degrees)
THICK = 2.0  # a side arm this many times thicker than the neurite it joins is suspicious


class BeforeEdit(Exception):
    """execute() failed before sending the edit, so nothing can have changed."""


def bisect(g):
    """Split connected graph g into two equal halves along the Fiedler vector."""
    nodes = list(g)
    L = laplacian(nx.to_scipy_sparse_array(g, nodelist=nodes, dtype=float))
    f = eigsh(sp.csr_matrix(L), k=2, sigma=-1e-3, which="LM")[1][:, 1]  # ponytail: shift-invert fine to ~1e5 nodes
    order = np.argsort(f); k = min(int(np.searchsorted(np.arange(1, len(nodes) + 1), len(nodes) / 2)) + 1, len(nodes) - 1)
    return [nodes[i] for i in order[:k]], [nodes[i] for i in order[k:]]


def chunk_xyz(ids, bits=BITS, layer_bits=8):
    """L2 node or supervoxel IDs -> chunk coordinates. ID layout: [layer | x | y | z | segment].
    bits varies by volume (NGC-13 uses 6): see geometry()."""
    ids = np.asarray(ids, dtype=np.uint64); m = np.uint64(2 ** bits - 1); top = 64 - layer_bits
    return np.stack([(ids >> np.uint64(top - (k + 1) * bits)) & m for k in range(3)], 1).astype(float)


def geometry(cg):
    """The volume's ID layout, chunk size, voxel size (nm), voxel offset and size, read from the chunkedgraph's segmentation_info.
    These differ between datastacks; wrong values put terminal points in the wrong place or outside the volume."""
    try:
        info = cg.segmentation_info; info = info() if callable(info) else info
        g, sc = info["graph"], info["scales"][0]; masks = g["spatial_bit_masks"]
        return dict(bits=int(masks.get("2", masks.get(2))), layer_bits=int(g.get("n_bits_for_layer_id", 8)),
                    chunk=[int(x) for x in g["chunk_size"][:3]], res=[float(x) for x in sc["resolution"][:3]],
                    offset=[int(x) for x in sc.get("voxel_offset", [0, 0, 0])[:3]], size=[int(x) for x in sc["size"][:3]], source="segmentation_info")
    except Exception as e:
        return dict(bits=BITS, layer_bits=8, chunk=[CHUNK_VOXELS] * 3, res=[float(NM_PER_VOXEL)] * 3, offset=[0, 0, 0], size=None,
                    source=f"NGC defaults ({type(e).__name__}: {e})")


def chunk_points(L, geo):
    """L2 node IDs -> their chunk centres in nm, clamped inside the volume."""
    c = chunk_xyz(L, geo["bits"], geo["layer_bits"]); ch, off = np.array(geo["chunk"]), np.array(geo["offset"])
    v = off + c * ch + ch // 2
    if geo["size"]: v = np.clip(v, off, off + np.array(geo["size"]) - 1)
    return (v * np.array(geo["res"])).tolist()


def ball(g, half, n):
    """Connected BFS ball of up to n nodes, grown from the deepest node of half's largest component."""
    h = g.subgraph(max(nx.connected_components(g.subgraph(half)), key=len))
    edge = [x for x in h if any(m not in h for m in g[x])] or list(h)[:1]
    d = nx.multi_source_dijkstra_path_length(h, edge); seed = max(d, key=d.get)
    return ([seed] + [v for _, v in nx.bfs_edges(h, seed)])[:n]


def spread(g, nodes, k, ok=None):
    """Farthest-point sample of k nodes by hops within nodes, picking only from ok nodes when the ball has any."""
    h = g.subgraph(nodes); cand = [n for n in nodes if ok is None or n in ok] or nodes
    pick = [cand[0]]; dist = nx.single_source_shortest_path_length(h, cand[0])
    for _ in range(min(k, len(cand)) - 1):
        i = max(cand, key=lambda n: dist.get(n, -1)); pick.append(i)
        di = nx.single_source_shortest_path_length(h, i); dist = {n: min(dist[n], di.get(n, dist[n])) for n in dist}
    return pick


def choose_terminals(g, xyz, k=40, frac=0.2, ok=None):
    """-> (source L2 nodes, sink L2 nodes, (n, m)). The first n sources and m sinks are the core terminals, drawn from two
    compact balls at opposite ends; the rest are outermost nodes, added to widen the server's cut box. xyz: node -> position.
    ok: preferred terminal nodes (L2 nodes with 2+ supervoxels, whose supervoxels all have edges inside the chunk)."""
    A, B = bisect(g); n = int(frac * len(g))
    ballA, ballB = ball(g, A, n), ball(g, B, n)
    S, T = spread(g, ballA, k, ok), spread(g, ballB, k, ok); core = (len(S), len(T))
    dA, dB = nx.multi_source_dijkstra_path_length(g, ballA), nx.multi_source_dijkstra_path_length(g, ballB)
    nodes = list(g); p = np.array([xyz[x] for x in nodes]); good = np.array([ok is None or x in ok for x in nodes])
    def extreme(ax, f):  # an outermost node on this axis, preferring an ok one at the same coordinate
        at = p[:, ax] == f(p[:, ax]); return nodes[int(np.flatnonzero(at & good)[0] if (at & good).any() else np.flatnonzero(at)[0])]
    for x in {extreme(ax, f) for ax in range(3) if np.ptp(p[:, ax]) for f in (np.min, np.max)}:  # flat axes bound nothing
        side = S if dA[x] <= dB[x] else T
        if x not in S and x not in T: side.append(x)
    return S, T, core


def l2_graph(cg, root):
    ids = [int(i) for i in cg.get_leaves(root, stop_layer=2)]
    g = nx.Graph(); g.add_nodes_from(ids); g.add_edges_from(map(tuple, np.asarray(cg.level2_chunk_graph(root)).tolist()))
    return ids, g


def require_latest(cg, root):
    if not cg.is_latest_roots([root])[0]:
        raise ValueError(f"not the latest root; latest: {', '.join(str(int(x)) for x in cg.get_latest_roots(root))}")


def pack(root, geo, pos, leaves, S, T, core):
    """The terminal file that preview and execute use. pos: L2 node -> position in nm."""
    return dict(root=root, geometry=geo, source_points=[pos[x] for x in S], sink_points=[pos[x] for x in T],
                source_supervoxels=[leaves[x][0] for x in S], sink_supervoxels=[leaves[x][0] for x in T],
                source_core=core[0], sink_core=core[1], passed=False)


def arms(g, centre):
    """The pieces of nearby graph that leave centre and run REACH hops or more. -> [{L2 node: hops from centre}]"""
    depth = nx.multi_source_dijkstra_path_length(g, centre, cutoff=REACH)
    near = g.subgraph([n for n, d in depth.items() if d])
    return [{n: depth[n] for n in c} for c in nx.connected_components(near) if max(depth[n] for n in c) == REACH]


def hot_points(g, pos, thick=None, top=5):
    """Places where two neurites look joined by mistake, best first. pos: L2 node -> nm; thick: L2 node -> radius in nm.
    Two shapes are looked for, at one node or across a short link: four arms that pair into two straight paths, and
    (only with thickness) a much thicker arm on the side of a straight thinner neurite."""
    thick = thick or {}
    junctions = {n for n, d in g.degree() if d >= 3}
    centres = {frozenset(path) for v in junctions for w, path in nx.single_source_shortest_path(g, v, cutoff=2).items() if w in junctions}
    found = []
    for centre in centres:
        a = sorted(arms(g, centre), key=len, reverse=True)[:4]
        if len(a) < 3: continue
        at = np.mean([pos[n] for n in centre], axis=0)
        unit = lambda v: v / (np.linalg.norm(v) or 1)
        base = [np.mean([pos[c] for n, d in x.items() if d == 1 for c in g[n] if c in centre], axis=0) for x in a]  # where it leaves
        far = [np.mean([pos[n] for n, d in x.items() if d > REACH // 2], axis=0) for x in a]
        h = [unit(f - b) for f, b in zip(far, base)]

        def straight(i, j):  # 1 when the two arms are one straight line through the junction, not two parallel ones
            u = unit(far[j] - far[i])
            return float(min(-h[i] @ h[j], -h[i] @ u, h[j] @ u))

        if len(a) == 4:
            score, p, q = max((min(straight(*p), straight(*q)), p, q) for p, q in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))))
            why, source, sink = "Two neurites seem to cross or touch", [a[i] for i in p], [a[i] for i in q]
        else:
            score, i, j = max((straight(i, j), i, j) for i, j in ((0, 1), (0, 2), (1, 2)))
            k = 3 - i - j
            r = [[thick[n] for n, d in x.items() if d > 1 and n in thick] for x in a]
            if score < STRAIGHT or not all(r): continue
            r = [float(np.median(x)) for x in r]
            if r[k] < THICK * max(r[i], r[j]): continue
            why = f"A process {r[k] / max(r[i], r[j]):.1f} times thicker joins a thinner neurite"
            score, source, sink = 1 - max(r[i], r[j]) / r[k], [a[k]], [a[i], a[j]]
        if len(a) == 4 and score < STRAIGHT: continue
        found.append(dict(why=why, score=score, at=at.tolist(), centre=centre, source=source, sink=sink))
    picked, taken = [], set()
    for c in sorted(found, key=lambda c: (-c["score"], len(c["centre"]), min(c["centre"]))):
        if c["centre"] & taken: continue  # the same place seen twice
        pieces = list(nx.connected_components(g.subgraph(set(g) - c["centre"])))  # slow on big graphs, hence only here
        small = min(sum(len(p) for p in pieces if any(p & x.keys() for x in c[side])) for side in ("source", "sink"))
        if small < MIN_L2: continue  # a twig, not another neuron
        picked.append(dict(c, rank=c["score"] + small / len(g)))  # bigger pieces first among equally convincing places
        taken |= set(nx.multi_source_dijkstra_path_length(g, c["centre"], cutoff=REACH))
        if len(picked) == 4 * top: break
    return sorted(picked, key=lambda c: -c["rank"])[:top]


def arm_terminals(side, ok=None, k=5):
    """Up to k nodes per arm, away from the junction, preferring ok ones."""
    out = []
    for arm in side:
        far = [n for n, d in arm.items() if d > 1]
        out += sorted([n for n in far if ok is None or n in ok] or far, key=lambda n: (-arm[n], n))[:k]
    return out


def terminals(cg, root, path):
    """Choose terminals and save them to path. Points are chunk centres in nm, which the server accepts as approximate."""
    ids, g = l2_graph(cg, root); geo = geometry(cg)
    if len(ids) < MIN_L2: raise ValueError(f"only {len(ids)} L2 nodes: too small to split (minimum {MIN_L2})")
    leaves = {int(k): [int(s) for s in v] for k, v in cg.get_leaves_many(ids, stop_layer=1).items()}
    pos = dict(zip(ids, chunk_points(ids, geo)))
    S, T, core = choose_terminals(g, pos, ok={x for x in ids if len(leaves[x]) > 1})
    t = pack(root, geo, pos, leaves, S, T, core)
    with open(path, "w") as f: json.dump(t, f)
    return t, ids, g, leaves


def core_terminals(t):
    """Only the core terminals, dropping the outermost nodes whose paths to their side are long and may cross the other."""
    return {f"{s}_{k}": t[f"{s}_{k}"][:t[f"{s}_core"]] for s in ("source", "sink") for k in ("points", "supervoxels")}


def half_terminals(t, rng):
    """A random half of each side's terminals (points and supervoxels kept paired), at least one per side."""
    out = {}
    for side in ("source", "sink"):
        n = len(t[f"{side}_points"]); keep = sorted(rng.choice(n, max(1, n // 2), replace=False))
        out[f"{side}_points"] = [t[f"{side}_points"][i] for i in keep]
        out[f"{side}_supervoxels"] = [t[f"{side}_supervoxels"][i] for i in keep]
    return out


def preview(cg, root, path):
    """Read-only server preview. Saves the terminals, and marks them passed only if the cut looks real."""
    require_latest(cg, root)
    t, ids, g, leaves = terminals(cg, root, path)
    return check_cut(cg, t, ids, g, leaves, path, MIN_SMALLER_SIDE * len(ids))


def check_cut(cg, t, ids, g, leaves, path, min_side):
    """Preview the cut between t's terminals, judge it and save it. min_side: fewest L2 nodes allowed on a side."""
    root = t["root"]
    sv2l2 = {s: l2 for l2, l in leaves.items() for s in l}; t0 = time.time(); rng = np.random.default_rng(0)
    tried = []  # terminal counts per attempt, reported if every attempt fails
    for attempt in range(RETRIES + 1):
        tried.append(f"{len(t['source_points'])}+{len(t['sink_points'])}")
        try:
            src, snk, ok, other = cg.preview_split(t["source_points"], t["sink_points"], root, source_supervoxels=t["source_supervoxels"],
                                                   sink_supervoxels=t["sink_supervoxels"], return_additional_ccs=True)
            break
        except Exception as e:  # retry fewer terminals: core only on a path overlap, then random halves of what is left
            if not (BAD_TERMINAL in str(e) or OVERLAP in str(e)): raise
            if attempt == RETRIES: raise RuntimeError(f"{len(tried)} attempts, source+sink terminals {', '.join(tried)}; last error: {e}") from e
            if not attempt: base = dict(t)
            extra = len(base["source_points"]) > base["source_core"] or len(base["sink_points"]) > base["sink_core"]
            if OVERLAP in str(e) and extra: base = dict(base, **core_terminals(base)); t = dict(base)
            else: t = dict(base, **half_terminals(base, rng))
    src, snk = set(map(int, src)), set(map(int, snk)); oth = {int(s) for c in other for s in c}
    missing = set(sv2l2) - src - snk - oth
    a, b = {sv2l2[s] for s in src}, {sv2l2[s] for s in snk}; both = a & b; neither = set(ids) - a - b
    links = [c for c in nx.connected_components(g.subgraph(set(ids) - both)) if c & (a - b) and c & (b - a)]
    right = all(s in src for s in t["source_supervoxels"]) and all(s in snk for s in t["sink_supervoxels"])
    t["passed"] = bool(ok and not links and right and len(missing) <= MAX_MISSING * len(sv2l2)
                       and min(len(a), len(b)) >= min_side)
    with open(path, "w") as f: json.dump(t, f)
    return dict(passed=t["passed"], legal=bool(ok), source_l2=len(a - b), sink_l2=len(b - a), both_l2=len(both), neither_l2=len(neither),
                missing_sv=len(missing), total_sv=len(sv2l2), links=len(links), seconds=round(time.time() - t0), terminals=t)


def hot_splits(cg, root, path, shape=None, top=5, view=None):
    """Read-only. Find likely merge points and preview a cut at each, best first, yielding one result at a time.
    shape(ids) -> {L2 node: {"rep_coord_nm": [x, y, z], "max_dt_nm": radius}} from the L2 cache, {} without one.
    view: nm per voxel in the viewer the positions are pasted into; often finer than the segmentation's own."""
    require_latest(cg, root)
    ids, g = l2_graph(cg, root); geo = geometry(cg)
    if len(ids) < MIN_L2: raise ValueError(f"only {len(ids)} L2 nodes: too small to split (minimum {MIN_L2})")
    data = shape(ids) if shape else {}
    pos = dict(zip(ids, chunk_points(ids, geo)))
    pos.update({n: d["rep_coord_nm"] for n, d in data.items() if d.get("rep_coord_nm")})
    found = hot_points(g, pos, {n: d["max_dt_nm"] for n, d in data.items() if d.get("max_dt_nm")}, top)
    if not found: return
    leaves = {int(k): [int(s) for s in v] for k, v in cg.get_leaves_many(ids, stop_layer=1).items()}
    ok = {x for x in ids if len(leaves[x]) > 1}
    res = view or geo["res"]
    for c in found:
        S, T = arm_terminals(c["source"], ok), arm_terminals(c["sink"], ok)
        out = dict(why=c["why"], voxel=[int(v / r) for v, r in zip(c["at"], res)], res=res, of=len(found),
                   thickness=bool(data), passed=False)
        try:  # one rejected place must not hide the others
            p = check_cut(cg, pack(root, geo, pos, leaves, S, T, (len(S), len(T))), ids, g, leaves, path, MIN_L2)
            out.update(passed=p["passed"], sizes=[p["source_l2"], p["sink_l2"]], terminals=p["terminals"])
        except Exception as e:
            out.update(error=str(e))
        yield out


def execute(cg, root, path, log, no_preview=False):
    """REAL EDIT, no retries. Uses the terminals of a passed preview, or fresh ones if no_preview."""
    try:
        require_latest(cg, root)
        if no_preview: t = terminals(cg, root, path)[0]
        else:
            with open(path) as f: t = json.load(f)
        assert t["root"] == root and (no_preview or t["passed"]), "no passing preview saved for this root"
        n_sv = len(cg.get_leaves(root)); t0 = time.time()
    except Exception as e:
        raise BeforeEdit(str(e)) from e
    op, new = cg.execute_split(t["source_points"], t["sink_points"], root,
                               source_supervoxels=t["source_supervoxels"], sink_supervoxels=t["sink_supervoxels"])
    new = [int(r) for r in new]
    sizes, separated, verify_error = [], True, None
    try:  # the log row must survive a failed verification read, and the edit has already applied
        time.sleep(2); total = 0
        src, snk = set(t["source_supervoxels"]), set(t["sink_supervoxels"])
        for r in new:
            ids, g = l2_graph(cg, r); svs = set(cg.get_leaves(r).tolist()); total += len(svs); sizes.append(len(ids))
            separated = separated and not (svs & src and svs & snk)
            if not nx.is_connected(g): raise ValueError(f"piece {r} is disconnected")
        if total != n_sv: raise ValueError(f"supervoxels changed: {n_sv} before, {total} after")
    except Exception as e:
        verify_error = str(e)[:500]; separated = separated if len(sizes) == len(new) else None  # None = not fully checked
    finally:
        res = np.array(t.get("geometry", {}).get("res", [NM_PER_VOXEL] * 3))
        vox = lambda P, V: [(int(s), (np.array(p) / res).astype(int).tolist()) for s, p in zip(V, P)]
        with open(log, "a", newline="") as f:
            csv.writer(f).writerow([op, root, *new, *sizes, str(vox(t["source_points"], t["source_supervoxels"])), str(vox(t["sink_points"], t["sink_supervoxels"]))])
    return dict(op=int(op), new=new, sizes=sizes, separated=separated, verify_error=verify_error, seconds=round(time.time() - t0))
