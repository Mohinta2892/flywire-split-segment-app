# -*- coding: utf-8 -*-
"""
Created on Thu Nov 19 10:51:23 2026

@author: Pedro Gomez Galvez
"""

"""Tab 1: Length-based recursive binary segment splitter workers."""
import json
import time
from autosplit import splitter as bs
from lib import store


def connect(sample):
    from caveclient import CAVEclient
    return CAVEclient(datastack_name=store.SAMPLES[sample], server_address=store.SERVER).chunkedgraph


def l2_data(sample, ids):
    """{L2 node: position and radius} from CAVE's L2 cache, or {} if this datastack has none."""
    from caveclient import CAVEclient
    try:
        client = CAVEclient(datastack_name=store.SAMPLES[sample], server_address=store.SERVER)
        data = client.l2cache.get_l2data(ids, attributes=["rep_coord_nm", "max_dt_nm"])
        return {int(k): v for k, v in data.items() if v}
    except Exception:
        return {}


def viewer_resolution(sample):
    """nm per voxel in Neuroglancer for this datastack, or None if CAVE can't say."""
    from caveclient import CAVEclient
    try:
        client = CAVEclient(datastack_name=store.SAMPLES[sample], server_address=store.SERVER)
        return [float(x) for x in client.info.viewer_resolution()]
    except Exception:
        return None


def add(sample, root, rounds, parent, preview, hot=False):
    """Record a job and queue it. A previewed job splits without asking if its preview passes.
    A hot job only looks for likely merge points; the user picks which one to split."""
    with store.lock:
        j = dict(
            id=len(store.jobs),
            sample=sample,
            root=root,
            status="queued",
            message="",
            started=time.time(),
            rounds=rounds,
            parent=parent,
            hot=hot,
        )
        store.jobs.append(j)
        store.save()
    if hot:
        store.pool.submit(run_hot, j)
    elif preview:
        store.pool.submit(run_preview, j)
    else:
        store.pool.submit(run_split, j, True)


def not_run(j):
    left = j.get("rounds", 1) - 1
    return f" {left} more round(s) not run on this branch." if left else ""


def run_preview(j):
    store.update(j, status="previewing", started=time.time())
    try:
        p = bs.preview(connect(j["sample"]), int(j["root"]), store.paths(j["root"])[0])
        msg = (
            f"Would give {p['source_l2']} / {p['sink_l2']} L2 ({p['both_l2']} on both sides, {p['neither_l2']} on neither). "
            f"Missing supervoxels {p['missing_sv']} of {p['total_sv']}, links between sides {p['links']}, {p['seconds']} s."
        )
        store.update(j, status="preview_passed" if p["passed"] else "preview_failed", message=msg)
    except Exception as e:
        store.update(j, status="failed", message=f"Preview failed, nothing was edited: {store.brief(e)}", **store.failure(e))
    else:
        if p["passed"]:
            run_split(j, False)


def run_hot(j):
    store.update(j, status="previewing", started=time.time(), message="Looking for likely merge points...")
    try:
        found, view = [], viewer_resolution(j["sample"])
        shape = lambda ids: l2_data(j["sample"], ids)
        for c in bs.hot_splits(connect(j["sample"]), int(j["root"]), store.paths(j["root"])[0], shape, view=view):
            if "error" in c:
                c["error"] = store.brief(c["error"], 200)
            found.append(c)
            store.update(j, candidates=list(found), message=f"Previewed {len(found)} of {c['of']} likely merge points...")
    except Exception as e:
        return store.update(j, status="failed", message=f"Nothing was edited: {store.brief(e)}", **store.failure(e))
    if not found:
        return store.update(j, status="preview_failed", message="No likely merge point found. Start cuts by length instead.")
    note = "" if found[0]["thickness"] else " No L2 cache here: thickness was not used and positions are approximate."
    if not view:
        note += " Couldn't read Neuroglancer's voxel size, so a pasted position may land in the wrong place."
    msg = f"{sum(c['passed'] for c in found)} of {len(found)} likely merge points give a clean cut. Look at one before you split.{note}"
    store.update(j, status="hot", message=msg)


def run_split(j, no_preview):
    store.update(j, status="splitting", started=time.time(), message="")
    try:
        cg = connect(j["sample"])
    except Exception as e:
        return store.update(j, status="failed", message=f"Nothing was edited, couldn't connect to CAVE: {store.brief(e)}", **store.failure(e))
    try:
        r = bs.execute(cg, int(j["root"]), *store.paths(j["root"]), no_preview)
    except bs.BeforeEdit as e:
        return store.update(j, status="failed", message=f"Nothing was edited: {store.brief(e)}", **store.failure(e))
    except Exception as e:
        return store.update(
            j,
            status="unknown",
            message=f"The edit may still have applied: {store.brief(e)}. Wait a few minutes, then re-check.",
            **store.failure(e),
        )
    sized = len(r["sizes"]) == len(r["new"])
    pieces = sorted(zip(r["new"], r["sizes"]), key=lambda x: -x[1]) if sized else [(x, None) for x in r["new"]]
    msg = f"Op {r['op']}, {r['seconds']} s: " + ", ".join(f"{x} ({n} L2)" if n is not None else str(x) for x, n in pieces) + "."
    if r["verify_error"]:
        msg += f" The edit applied, but its checks failed: {r['verify_error']}"
    clean = sized and r["separated"] is True and not r["verify_error"]
    if not clean:
        msg += not_run(j)
    store.update(j, status="not_separated" if r["separated"] is False else "split", message=msg, pieces=[(str(x), n) for x, n in pieces] if sized else None)
    store.record_change(
        system="CAVE",
        project=j["sample"],
        target=store.SAMPLES.get(j["sample"], ""),
        action="Merge Point Split" if j.get("hot") else "Auto Split",
        before_ids=j["root"],
        after_ids=", ".join(str(x) for x, _ in pieces),
        operation_id=str(r.get("op", "")),
        summary=msg,
    )
    if clean and j.get("rounds", 1) > 1:
        for root, n in pieces[:2]:
            if n >= bs.MIN_L2:
                add(j["sample"], str(root), j["rounds"] - 1, j["id"], not no_preview)


def run_recheck(j):
    try:
        cg = connect(j["sample"])
        if cg.is_latest_roots([int(j["root"])])[0]:
            store.update(j, status="failed", message="The root hasn't changed. If the server is still working, the edit could still apply.")
        else:
            latest_str = ", ".join(str(int(x)) for x in cg.get_latest_roots(int(j["root"])))
            msg = "The edit applied. Latest roots: " + latest_str + "." + not_run(j)
            store.update(j, status="split", message=msg)
            store.record_change(
                system="CAVE",
                project=j["sample"],
                target=store.SAMPLES.get(j["sample"], ""),
                action="Auto Split (Confirmed)",
                before_ids=j["root"],
                after_ids=latest_str,
                operation_id="",
                summary=msg,
            )
    except Exception as e:
        store.update(j, status="unknown", message=f"Re-check failed: {store.brief(e)}", **store.failure(e))


def start(sample, root, preview, rounds=1, hot=False):
    """-> (http code, error message)."""
    if sample not in store.SAMPLES:
        return 400, "Unknown sample"
    if not (isinstance(root, str) and root.isascii() and root.isdigit() and 0 < int(root) < 2**64):
        return 400, "Enter one segment ID, as a number"
    if not (isinstance(preview, bool) and isinstance(hot, bool)):
        return 400, "Bad request"
    if type(rounds) is not int or not 1 <= rounds <= store.MAX_ROUNDS:
        return 400, f"Rounds must be a whole number from 1 to {store.MAX_ROUNDS}"
    root = str(int(root))
    with store.lock:
        for j in store.jobs:
            if j["root"] == root and j["status"] in store.RUNNING:
                return 409, "This segment is already running"
            if j["root"] == root and j["status"] == "unknown":
                return 409, "This segment's last edit has an unknown outcome. Re-check it first."
        add(sample, root, 1 if hot else rounds, None, preview, hot)
    return 200, ""


def act(job_id, action, pick=None):
    with store.lock:
        j = next((x for x in store.jobs if x["id"] == job_id), None)
        if not j:
            return 404, "Unknown job"
        if action == "split" and j["status"] == "preview_passed":
            store.update(j, status="queued", started=time.time())
            store.pool.submit(run_split, j, False)
        elif (action == "split_at" and j["status"] == "hot" and type(pick) is int
              and 0 <= pick < len(j["candidates"]) and j["candidates"][pick]["passed"]):
            if any(x["root"] == j["root"] and (x["status"] in store.RUNNING or x["status"] == "unknown") for x in store.jobs):
                return 409, "This segment is busy: wait for its other job, or re-check it"
            with open(store.paths(j["root"])[0], "w") as f:
                json.dump(j["candidates"][pick]["terminals"], f)
            store.update(j, status="queued", started=time.time())
            store.pool.submit(run_split, j, False)
        elif action == "recheck" and j["status"] == "unknown":
            store.pool.submit(run_recheck, j)
        else:
            return 409, f"Can't {action} a job in this state"
    return 200, ""