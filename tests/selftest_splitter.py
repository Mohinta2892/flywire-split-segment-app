"""Checks for autosplit/splitter.py against a fake chunkedgraph."""
import json, os, tempfile

import networkx as nx
import numpy as np

from autosplit.splitter import (BAD_TERMINAL, OVERLAP, RETRIES, BeforeEdit, choose_terminals, chunk_points,
                                chunk_xyz, execute, geometry, hot_points, hot_splits, preview)


def check_hot_points():
    """Crossing, touching and thick-on-thin merges are found on made-up neurites; ordinary branches are not."""
    node = lambda x, y: (2 << 56) | (x << 49) | (y << 42) | 1
    line = lambda pts: [node(x, y) for x, y in pts]
    across, down = line((x, 20) for x in range(5, 36)), line((20, y) for y in range(5, 36))
    pos = lambda g: {n: chunk_xyz([n])[0] * 2000 for n in g}

    def graph(*paths):
        g = nx.Graph()
        for p in paths:
            nx.add_path(g, p)
        return g

    def sides(c):
        return {frozenset(n for arm in c[s] for n in arm) for s in ("source", "sink")}

    def lies_on(c, one, two):
        a, b = sides(c)
        return (a <= set(one) and b <= set(two)) or (a <= set(two) and b <= set(one))

    cross = graph(across, down)
    (c,) = hot_points(cross, pos(cross))
    assert lies_on(c, across, down), "a crossing must pair each neurite's two ends"
    other = line((x, 22) for x in range(5, 36))  # a second neurite running through, joined by one short link
    touch = graph(across, other, line([(20, 20), (20, 21), (20, 22)]))
    (c,) = hot_points(touch, pos(touch))
    assert lies_on(c, across, other), "two neurites joined by a short link must be separated"
    stem = line((20, y) for y in range(20, 36))
    branch = graph(across, stem)
    radius = lambda thick: {n: (thick if n in stem[1:] else 200) for n in branch}
    assert hot_points(branch, pos(branch)) == [] and hot_points(branch, pos(branch), radius(100)) == [], "an ordinary branch"
    (c,) = hot_points(branch, pos(branch), radius(800))
    assert "thicker" in c["why"] and lies_on(c, stem, across), c["why"]
    twig = graph(across, line((20, y) for y in range(20, 25)), line((20, y) for y in range(20, 15, -1)))
    assert hot_points(twig, pos(twig)) == [], "two short twigs are not a second neuron"

    mid = node(20, 20)
    leaves = {n: [n + 1] for n in cross}
    leaves[mid] = [mid + 1, mid + 2]
    one, two = {n + 1 for n in across if n != mid} | {mid + 1}, {n + 1 for n in down if n != mid} | {mid + 2}

    class CG:
        is_latest_roots = staticmethod(lambda r: [True])
        get_leaves = staticmethod(lambda r, stop_layer=1: np.array(list(cross)))
        level2_chunk_graph = staticmethod(lambda r: [list(e) for e in cross.edges])
        get_leaves_many = staticmethod(lambda ids, stop_layer=1: {n: leaves[n] for n in ids})

        def preview_split(self, sp_, tp, r, source_supervoxels, sink_supervoxels, return_additional_ccs):
            a, b = (one, two) if set(source_supervoxels) <= one else (two, one)
            assert set(source_supervoxels) <= a and set(sink_supervoxels) <= b, "terminals must stay on their neurite"
            return sorted(a), sorted(b), True, []

    path = os.path.join(tempfile.mkdtemp(), "t.json")
    (r,) = list(hot_splits(CG(), 1, path))
    assert r["passed"] and r["sizes"] == [30, 30] and r["of"] == 1 and not r["thickness"] and r["terminals"]["root"] == 1, r
    shape = lambda ids: {n: {"rep_coord_nm": list(pos(cross)[n]), "max_dt_nm": 200} for n in ids}
    assert next(hot_splits(CG(), 1, path, shape))["thickness"]
    (v,) = hot_splits(CG(), 1, path, view=[r["res"][0] / 4] * 3)  # a viewer with voxels 4x finer
    assert v["voxel"][0] in range(4 * r["voxel"][0], 4 * r["voxel"][0] + 4) and v["res"] == [r["res"][0] / 4] * 3, v


def selftest():
    """Terminals, preview and execute on a two-lobe graph with a fake chunkedgraph. Makes no CAVE calls."""
    check_hot_points()
    node = lambda x, y: (2 << 56) | (x << 49) | (y << 42) | 1
    g = nx.grid_2d_graph(10, 10); lobe2 = nx.grid_2d_graph(10, 10)
    full = nx.Graph(); full.add_edges_from((node(*u), node(*v)) for u, v in g.edges)
    full.add_edges_from((node(u[0] + 20, u[1]), node(v[0] + 20, v[1])) for u, v in lobe2.edges)
    X = node(15, 5); full.add_edge(node(9, 5), X); full.add_edge(X, node(20, 5))  # the cut passes through X: one SV per side
    left = [n for n in full if chunk_xyz([n])[0, 0] < 15]; right = [n for n in full if chunk_xyz([n])[0, 0] > 15]
    leaves = {n: [n + 1] for n in full}; leaves[X] = [X + 1, X + 2]
    left_sv, right_sv = [n + 1 for n in left] + [X + 1], [n + 1 for n in right] + [X + 2]
    ROOT, A, B = 1, 2, 3; parts = {ROOT: list(full), A: left + [X], B: right + [X], 4: left[:3]}
    svs = {ROOT: left_sv + right_sv, A: left_sv, B: right_sv, 4: [n + 1 for n in left[:3]]}

    class FakeCG:
        latest = True
        def is_latest_roots(self, r): return [self.latest]
        def get_latest_roots(self, r): return [A, B]
        def get_leaves(self, r, stop_layer=1): return np.array(parts[r] if stop_layer == 2 else svs[r])
        def level2_chunk_graph(self, r): return [list(e) for e in full.subgraph(parts[r]).edges]
        def get_leaves_many(self, ids, stop_layer=1): return {n: leaves[n] for n in ids}
        fail, msg = 0, BAD_TERMINAL
        def preview_split(self, sp_, tp, r, source_supervoxels, sink_supervoxels, return_additional_ccs):
            self.sent = len(sp_) + len(tp)
            if self.fail: self.fail -= 1; raise RuntimeError(f"Server Error: Paths {self.msg} labels" if self.msg == OVERLAP else f"{self.msg}: 9939")
            on_left = bool(set(source_supervoxels) & set(left_sv))
            return (left_sv, right_sv, True, []) if on_left else (right_sv, left_sv, True, [])
        def execute_split(self, sp_, tp, r, source_supervoxels, sink_supervoxels): return 7, [A, B]

    class Info: segmentation_info = {"graph": {"chunk_size": [128, 128, 64], "n_bits_for_layer_id": 8, "spatial_bit_masks": {"2": 9}},
                                     "scales": [{"resolution": [4, 4, 40], "voxel_offset": [100, 0, 10], "size": [1000, 1000, 100]}]}
    geo = geometry(Info()); assert geo["bits"] == 9 and geo["res"] == [4, 4, 40] and geo["source"] == "segmentation_info", geo
    n9 = (2 << 56) | (3 << 47) | (1 << 38) | (5 << 29) | 1  # chunk (3, 1, 5) with 9-bit coordinates
    assert chunk_points([n9], geo) == [[(100 + 3 * 128 + 64) * 4, (128 + 64) * 4, (10 + 99) * 40]], "z clamps inside the volume"
    assert geometry(object())["source"].startswith("NGC defaults")
    d = tempfile.mkdtemp(); path, log = os.path.join(d, "t.json"), os.path.join(d, "log.csv"); cg = FakeCG()
    S, T, core = choose_terminals(full, dict(zip(full, chunk_xyz(list(full)).tolist())), k=5)
    assert core == (5, 5) and len(S) + len(T) > 10, "outermost nodes must come after the core terminals"
    assert not set(S) & set(T) and {n in left for n in S} != {n in left for n in T}, "sides should be the two lobes"
    p = chunk_xyz(S + T); q = chunk_xyz(list(full))
    assert (p.min(0) == q.min(0)).all() and (p.max(0) == q.max(0)).all(), "terminal box must cover the graph"
    try: execute(cg, ROOT, path, log); raise AssertionError("no preview saved")
    except BeforeEdit: pass
    r = preview(cg, ROOT, path); assert r["passed"] and r["missing_sv"] == 0 and r["links"] == 0, r
    r = execute(cg, ROOT, path, log); assert r["separated"] and r["sizes"] == [101, 101] and r["verify_error"] is None, r
    assert open(log).read().startswith("7,1,2,3,101,101,"), "edit must be logged"
    r = execute(cg, ROOT, path, log, no_preview=True); assert r["op"] == 7
    try: preview(cg, 4, path); raise AssertionError("small root must be refused")
    except ValueError as e: assert "too small" in str(e)
    n0 = len(json.load(open(path))["source_points"]); cg.fail = RETRIES
    r = preview(cg, ROOT, path); t = json.load(open(path))
    assert r["passed"] and 1 <= len(t["source_points"]) < n0 and len(t["source_points"]) == len(t["source_supervoxels"]), (r, t)
    cg.fail, cg.msg = 1, OVERLAP; preview(cg, ROOT, path); t = json.load(open(path))
    assert cg.sent == t["source_core"] + t["sink_core"] == len(t["source_points"]) + len(t["sink_points"]), "overlap must drop to core"
    cg.fail = 2; preview(cg, ROOT, path); assert cg.sent < len(t["source_points"]) + len(t["sink_points"]), "then halve the core"
    cg.fail, cg.msg = RETRIES + 1, BAD_TERMINAL
    try: preview(cg, ROOT, path); raise AssertionError("must give up after RETRIES")
    except RuntimeError as e: assert BAD_TERMINAL in str(e) and str(e).startswith(f"{RETRIES + 1} attempts"), e
    cg.latest = False
    try: execute(cg, ROOT, path, log); raise AssertionError("stale root must be refused")
    except BeforeEdit as e: assert "latest" in str(e)
