"""Whole-app checks, run with `python app.py --selftest`. No CAVE or CATMAID calls."""
import json, os, tempfile, threading, time, urllib.error, urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pandas as pd
import pymaid
import requests

from autosplit import service as autosplit, splitter as bs
from catmaid_cave_sync import export_jobs, service as catmaid
from catmaid_cave_sync.export import catmaid_matcher as matcher, planner_uploader as planner
from catmaid_cave_sync.export.skeletonizer import _make_clean_tree_neuron, _trim_tips
from lib import store
from tests.selftest_splitter import selftest as splitter_selftest
from web.server import PAGE, Handler


def check_config(d):
    """Unusable config files are refused; a good one is loaded."""
    cfg = os.path.join(d, "config.json")
    for bad in ("{", '{"samples": {}, "server_address": "https://x"}', '{"samples": {"A": "a"}, "server_address": "http://x"}'):
        with open(cfg, "w") as f:
            f.write(bad)
        try:
            store.load_config(cfg)
            raise AssertionError(f"bad config must be refused: {bad}")
        except SystemExit:
            pass
    with open(cfg, "w") as f:
        json.dump({"server_address": "https://x", "samples": {"NGC-11": "ngc11_datastack", "B": "b"}}, f)
    store.load_config(cfg)
    assert store.SERVER == "https://x" and store.SAMPLES == {"NGC-11": "ngc11_datastack", "B": "b"}


def check_tip_trim():
    # Tip trim: a thick tube (radius 300) and a branch thinner than the trim depth (radius 60), both ending at the surface
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    tube = lambda x0, x1, r, y: [(x, y + r * np.cos(a), r * np.sin(a)) for x in np.arange(x0, x1 + 1, 20) for a in ang]
    cap = lambda x, r, y: [(x, y + q * np.cos(a), q * np.sin(a)) for q in np.arange(0, r, 20) for a in ang]
    surface = np.array(tube(0, 3000, 300, 0) + cap(0, 300, 0) + cap(3000, 300, 0) + tube(1500, 3000, 60, 900) + cap(3000, 60, 900))
    trunk = [(i + 1, i or -1, i * 50, 0) for i in range(61)]  # ends at x = 0 (the root) and 3000
    twig = [(100 + i, 99 + i if i else 31, 1500 + i * 50, 900) for i in range(31)]
    nrn = _make_clean_tree_neuron(pd.DataFrame([(n, p, x, y, 0) for n, p, x, y in trunk + twig], columns=["node_id", "parent_id", "x", "y", "z"]), 1, "t")
    left = _trim_tips(nrn, surface, 100).nodes
    x_of = lambda y: sorted(left[left.y == y].x)
    assert (x_of(0)[0], x_of(0)[-1]) == (100, 2900) and x_of(900)[0] == 1500 and 2900 <= x_of(900)[-1] < 3000, left
    assert (left.parent_id == -1).sum() == 1 and left.parent_id[left.parent_id > 0].isin(left.node_id).all(), "must stay one tree"


def check_overlap_cut():
    """Only tracings inside the segment cut a neuron, and crumbs between cuts are not uploaded."""
    x = np.arange(0, 60000, 160.0)
    nrn = _make_clean_tree_neuron(pd.DataFrame(dict(node_id=np.arange(1, len(x) + 1), parent_id=np.arange(len(x)), x=x, y=0.0, z=0.0)).replace({"parent_id": {0: -1}}), 1, "n")

    def tracing(skid, xs, ys):
        return pd.DataFrame(dict(skeleton_id=skid, node_id=np.arange(1, len(xs) + 1), parent_id=[-1] + list(range(1, len(xs))), x_nm=xs, y_nm=ys, z_nm=0.0))

    nx7, nx8 = np.arange(0, 60000, 800.0), np.arange(0, 30000, 700.0)
    passing = tracing(7, nx7, 420 + 280 * np.sin(nx7 / 450))  # a neighbour weaving past, in at three single nodes
    own = tracing(8, nx8, np.where(np.arange(len(nx8)) % 3, 80.0, 560.0))  # half of this neuron, unevenly centred
    client = type("C", (), dict(chunkedgraph=type("G", (), dict(is_latest_roots=staticmethod(lambda r: [True])))))
    fakes = dict(
        skeletonize_cave_roots_skeletor=lambda **kw: {1: nrn},
        map_nodes_to_cave=lambda df, *a, **kw: df.assign(root_id=np.where((df.skeleton_id == 8) | df.node_id.isin([10, 30, 50]), 1, 2)),
    )
    real = {k: getattr(planner, k) for k in (*fakes, "load_existing_catmaid_trees")}

    def plan(*tracings):
        trees = {int(t.skeleton_id.iloc[0]): dict(name="old", existing_nodes=t.drop(columns="skeleton_id")) for t in tracings}
        planner.load_existing_catmaid_trees = lambda *a, **kw: (trees, pd.concat(tracings, ignore_index=True))
        rows, bundle = planner.build_cave_export_plan([1], client, None, (8, 8, 8), (8, 8, 8))
        return rows[0], bundle["items"]["1"]["fragments"]

    for name, fake in fakes.items():
        setattr(planner, name, fake)
    try:
        row, frags = plan(passing)
        assert row["match_type"] == "0-Match (New)" and len(frags) == 1 and row["kept_nodes"] == len(x), row
        row, frags = plan(passing, own)
        assert row["paired_skids"] == "8" and len(frags) == 1, row
        assert frags[0]["nodes_df"].x.min() > 29000 and frags[0]["anchor"]["master_skid"] == 8, "only the untraced half is new"
        assert row["skeleton_pieces"] == 1
    finally:
        for name, fn in real.items():
            setattr(planner, name, fn)


def check_failed_search():
    """A CATMAID search that fails must stop the dry-run, never count as "nothing there"."""
    class RM:
        project_id = 1
        make_url = staticmethod(lambda *a: "u")

        def __init__(self, reply):
            self.reply = reply

        def fetch(self, url, post=None):
            if isinstance(self.reply, Exception):
                raise self.reply
            return self.reply

    search = lambda reply: matcher.load_existing_catmaid_trees(RM(reply), local_boxes_nm=[(0, 0, 0, 1, 1, 1)])
    real_retry = matcher.retry_call
    matcher.retry_call = lambda fn, **kw: fn()  # no back-off waits here
    try:
        assert search([])[0] == {}
        for reply in (RuntimeError("500 boom"), {"error": "boom"}):
            try:
                search(reply)
                raise AssertionError(f"failed search treated as empty: {reply}")
            except RuntimeError as e:
                assert "no plan was made" in str(e) and "boom" in str(e), e
    finally:
        matcher.retry_call = real_retry


def check_single_upload():
    """A gateway time-out must not send a skeleton twice: CATMAID may have saved it the first time."""
    rm = pymaid.CatmaidInstance(server="https://x.invalid", api_token="x" * 40, project_id=1, make_global=False, caching=False)
    sent = []

    def time_out(url, **kw):
        sent.append(url)
        raise requests.exceptions.HTTPError("504 Server Error: Gateway Time-out")

    rm.fetch = time_out
    nodes = pd.DataFrame([(1, -1, 0, 0, 0), (2, 1, 9, 0, 0), (3, 2, 18, 0, 0)], columns=["node_id", "parent_id", "x", "y", "z"])
    bundle = {"items": {"1": {"master_skid": None, "base_name": "n", "fragments": [{"name": "n", "nodes_df": nodes, "anchor": None}]}}}
    (row,) = planner.execute_cave_export_plan([{"cave_root_id": "1", "approve": True}], bundle, rm)
    assert len(sent) == 1 and row["status"] == "FAILED" and "not sent again" in row["details"], (sent, row)


def selftest():
    """Whole flow over real HTTP against a fake chunkedgraph. Makes no CAVE calls."""
    splitter_selftest()
    d = tempfile.mkdtemp()
    store.STATE_PATH = os.path.join(d, "jobs.json")
    store.CHANGELOG_JSON_PATH = os.path.join(d, "change_register.json")
    store.CHANGELOG_CSV_PATH = os.path.join(d, "change_register.csv")
    store.changelog.clear()
    check_config(d)

    class FakeCG:
        def is_latest_roots(self, r):
            return [False]

        def get_latest_roots(self, r):
            return [99]

    calls = []
    autosplit.connect = lambda sample: (calls.append(("connect", sample)), FakeCG())[1]
    store.paths = lambda root: ("p", "l")
    bs.preview = lambda cg, r, p: (
        calls.append(("preview", r)),
        dict(passed=r != 3, legal=True, source_l2=1, sink_l2=1, both_l2=0, neither_l2=0, missing_sv=0, total_sv=9, links=0, seconds=0),
    )[1]
    bs.execute = lambda cg, r, p, l, np: (
        calls.append(("execute", r, np)),
        dict(op=7, new=[r * 10, r * 10 + 1], sizes=[5, 50], separated=True, verify_error=None, seconds=0),
    )[1]
    s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{s.server_address[1]}"

    def req(path, body=None, token=store.TOKEN):
        r = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers={"X-Token": token})
        try:
            with urllib.request.urlopen(r) as x:
                return x.status, json.loads(x.read() or b"{}")
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def wait(job_id, status):
        for _ in range(200):
            st = req("/api/state")[1]["jobs"][job_id]["status"]
            if st == status:
                return
            time.sleep(.02)
        raise AssertionError(f"job {job_id} never reached {status}, is {st}")

    begin = lambda root, preview, sample="NGC-11": req("/api/start", dict(sample=sample, root=root, preview=preview))
    assert req("/api/state", token="wrong")[0] == 403 and req("/api/start", {}, token="")[0] == 403
    with urllib.request.urlopen(f"{base}/?token={store.TOKEN}") as x:
        assert b"Segment splitter" in x.read()
    with urllib.request.urlopen(f"{base}/help?token={store.TOKEN}") as x:
        h = x.read().decode()
    assert "How to use" in h and 'src="screenshots/' not in h
    try:
        urllib.request.urlopen(f"{base}/help?token=wrong")
        raise AssertionError("help must need the token")
    except urllib.error.HTTPError as e:
        assert e.code == 403
    assert "//" not in PAGE.split("<script>")[1]
    assert "/*style.css*/" not in PAGE and "/*app.js*/" not in PAGE, "web/index.html must include both files"
    assert "url(fonts/" not in PAGE and "url(fonts/" not in h, "fonts must be inlined"
    assert req("/api/state")[1]["samples"] == ["NGC-11", "B"]
    assert begin("abc", True)[0] == 400 and begin("1 2", True)[0] == 400 and begin("1", "yes")[0] == 400
    assert begin("1", True, "other")[0] == 400
    assert not calls

    assert begin("1", True)[0] == 200
    wait(0, "split")
    assert calls.index(("preview", 1)) < calls.index(("execute", 1, False))
    msg = req("/api/state")[1]["jobs"][0]["message"]
    assert msg.index("11 (50 L2)") < msg.index("10 (5 L2)"), msg
    assert req("/api/state")[1]["jobs"][0]["pieces"] == [["11", 50], ["10", 5]], "IDs must be text: JavaScript rounds 64-bit numbers"
    assert req("/api/act", {"id": 0, "action": "split"})[0] == 409
    assert begin("2", False)[0] == 200
    wait(1, "split")
    assert ("execute", 2, True) in calls
    assert begin("3", True)[0] == 200
    wait(2, "preview_failed")
    assert req("/api/act", {"id": 2, "action": "split"})[0] == 409

    def before(*a):
        raise bs.BeforeEdit("too small")

    bs.execute = before
    assert begin("4", False)[0] == 200
    wait(3, "failed")

    def boom(*a):
        raise RuntimeError("timeout")

    bs.execute = boom
    assert begin("5", False)[0] == 200
    wait(4, "unknown")
    assert begin("5", False)[0] == 409
    assert req("/api/act", {"id": 4, "action": "recheck"})[0] == 200
    wait(4, "split")
    assert "99" in req("/api/state")[1]["jobs"][4]["message"]

    def idle():
        for _ in range(500):
            if not any(j["status"] in store.RUNNING for j in req("/api/state")[1]["jobs"]):
                return time.sleep(.05)
            time.sleep(.02)
        raise AssertionError("jobs never finished")

    def tree(root, preview, rounds):
        n = len(store.jobs)
        assert req("/api/start", dict(sample="NGC-11", root=root, preview=preview, rounds=rounds))[0] == 200
        for _ in range(3):
            idle()
        return store.jobs[n:]

    for bad in (0, store.MAX_ROUNDS + 1, "2", True, 1.5):
        assert req("/api/start", dict(sample="NGC-11", root="6", preview=True, rounds=bad))[0] == 400
    cuts = lambda fn: setattr(bs, "execute", lambda cg, r, p, l, np: (calls.append(("execute", r, np)), dict(op=7, verify_error=None, seconds=0, separated=True) | fn(r))[1])
    two = lambda r: dict(new=[r * 10, r * 10 + 1], sizes=[50, 60])
    cuts(two)

    t = tree("6", True, 2)
    assert t[0]["status"] == "split" and len(t) == 3
    assert ("preview", 60) in calls and ("execute", 60, False) in calls and ("execute", 61, False) in calls
    assert not any(c[0] == "execute" and c[1] >= 600 for c in calls)
    assert [j["parent"] for j in store.jobs[-2:]] == [t[0]["id"]] * 2 and all(j["rounds"] == 1 for j in store.jobs[-2:])

    t = tree("7", False, 3)
    assert len(t) == 7 and all(j["status"] == "split" for j in t)
    assert ("execute", 700, True) in calls and ("preview", 70) not in calls

    cuts(lambda r: dict(new=[3, 30], sizes=[50, 60]) if r == 9 else two(r))
    tree("9", True, 2)
    assert ("execute", 3, False) not in calls and ("execute", 30, False) in calls

    cuts(lambda r: dict(new=[r * 10, r * 10 + 1, r * 10 + 2], sizes=[5, 50, 2]))
    assert [j["root"] for j in tree("11", False, 2)] == ["11", "111"]
    cuts(lambda r: dict(two(r), separated=False))
    t = tree("12", False, 2)
    assert len(t) == 1 and "not run" in t[0]["message"]
    cuts(lambda r: dict(two(r), verify_error="boom"))
    assert len(tree("13", False, 2)) == 1

    store.jobs[0]["status"] = "splitting"
    store.jobs[1]["status"] = "previewing"
    store.save()
    store.jobs.clear()
    store.load()
    assert store.jobs[0]["status"] == "unknown" and store.jobs[1]["status"] == "failed"
    e400 = RuntimeError(
        "4 attempts, source+sink terminals 46+44; last error: 400 Client Error: BAD REQUEST for url: https://x/split_preview content: "
        "b'{\\n \"code\": 400,\\n \"message\": \"[400]: Paths irreparably overlap.\",\\n \"timestamp\": \"t\"\\n}\\n'"
    )
    assert store.brief(e400) == "4 attempts, source+sink terminals 46+44; last error: 400 Client Error: BAD REQUEST ([400]: Paths irreparably overlap.)"
    e500 = RuntimeError("500 Server Error: Invalid vertex index: 9939 for url: https://x content:b'{\\n \"message\": \"Invalid vertex index: 9939\", \"traceback\": [\"...\"]'")
    assert store.brief(e500) == "500 Server Error: Invalid vertex index: 9939"
    assert store.brief(RuntimeError("x" * 900)).endswith("(Copy for the full text)")
    bs.preview = lambda cg, r, p: (_ for _ in ()).throw(e500)
    assert begin("20", True)[0] == 200
    jid = len(store.jobs) - 1
    wait(jid, "failed")
    j = req("/api/state")[1]["jobs"][jid]
    assert j["message"].endswith("9939") and "traceback" in j["detail"]

    def no_login(sample):
        raise RuntimeError(
            "401 Client Error: UNAUTHORIZED for url: https://x/info content: "
            "b'{\\n  \"error\": \"invalid_token\",\\n  \"message\": \"Unauthorized - Token is Invalid or Expired\"\\n}'"
        )

    autosplit.connect = no_login
    assert begin("21", False)[0] == 200
    jid = len(store.jobs) - 1
    wait(jid, "failed")
    j = req("/api/state")[1]["jobs"][jid]
    assert j["message"].startswith("Nothing was edited") and "CAVE token" in j["message"]

    # Splits (window 1) and exports (window 2) share one register: neither may drop the other's rows
    n = len(req("/api/changelog")[1]["entries"])
    svc = catmaid.init(d)
    svc._build_catmaid_instance = lambda cfg: None
    export_jobs.execute_cave_export_plan = lambda **kw: [
        dict(cave_root_id="1", status="SUCCESS", resulting_skids="50", fragment_names="a", nodes_added=9, annotations="", details=""),
        dict(cave_root_id="2", status="FAILED", resulting_skids="51", fragment_names="b", nodes_added=4, annotations="", details="timeout"),
        dict(cave_root_id="3", status="FAILED", resulting_skids="", fragment_names="", nodes_added=0, annotations="", details="timeout"),
    ]
    svc._export_plan = [dict(cave_root_id=r, approve=True) for r in ("1", "2")]
    svc._run_export_execute_worker("p", {}, [], {}, "", False)
    assert [(r["approve"], r.get("exported", False)) for r in svc._export_plan] == [(False, True), (False, False)], "a failed row must be unticked"
    assert req("/api/catmaid/state")[1]["sample_datastacks"] == store.SAMPLES, "both tabs must use the --config file"
    seen = req("/api/catmaid/state")[1]["changelog"]
    assert len(seen) == n + 2 and [x["after_ids"] for x in seen[:2]] == ["51", "50"], seen[:3]  # newest first; 3 uploaded nothing
    with open(store.CHANGELOG_JSON_PATH) as f:
        assert len(json.load(f)) == n + 2

    check_tip_trim()
    check_overlap_cut()
    check_failed_search()
    check_single_upload()
    print("selftest ok")
