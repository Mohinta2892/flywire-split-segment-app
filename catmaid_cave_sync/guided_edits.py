"""CATMAID -> CAVE: plan splits and merges from CATMAID skeletons, preview them, and apply them."""
import json
import re
import threading
import urllib.parse
import warnings

import navis
import numpy as np
import pandas as pd
import pymaid

from lib import store

from .export.catmaid_matcher import _get_neurons_fast, _no_pymaid_cache
from .export.retry import retry_call
from .parsing import parse_int_list
from .spatial_mapper import map_nodes_to_cave


class GuidedEdits:
    """Part of CatmaidService."""

    def _init_guided_edits(self) -> None:
        # CATMAID -> CAVE state
        self._status = "idle"
        self._progress = ""
        self._message = ""
        self._summary: dict | None = None
        self._splits: list[dict] = []
        self._merges: list[dict] = []
        self._audit: list[dict] = []
        self._plan_project: str | None = None

    def start_plan(self, d: dict) -> dict:
        proj = str(d.get("project_name") or "").strip()
        cfg = self._get_project_cfg(proj)
        mode = str(d.get("mode") or "annotation").strip().lower()
        query = str(d.get("query") or "").strip()
        min_nodes = max(1, int(d.get("min_nodes") or 3))
        force_refresh = bool(d.get("force_refresh", False))
        if not query:
            raise ValueError("Enter a CATMAID annotation or comma-separated skeleton IDs.")

        with self._lock:
            if self._status in ("loading", "executing"):
                raise RuntimeError("A CATMAID -> CAVE job is already running.")
            self._status = "loading"
            self._progress = "Connecting to CATMAID & CAVE..."
            self._message = ""
            self._summary = None
            self._splits = []
            self._merges = []
            self._audit = []
            self._plan_project = proj
            self._active_project = proj

        t = threading.Thread(
            target=self._run_plan_worker,
            args=(proj, cfg, mode, query, min_nodes, force_refresh),
            daemon=True,
        )
        t.start()
        return {"ok": True}

    def _run_plan_worker(
        self,
        proj: str,
        cfg: dict,
        mode: str,
        query: str,
        min_nodes: int,
        force_refresh: bool,
    ) -> None:
        def on_progress(msg: str, _pct: float | None = None) -> None:
            with self._lock:
                self._progress = str(msg)

        try:
            rm = self._build_catmaid_instance(cfg)
            cave_client = self._build_cave_client(cfg)
            cm_res = tuple(float(x) for x in cfg["catmaid_resolution_nm"])
            cave_res = tuple(float(x) for x in cfg["cave_resolution_nm"])
            unit = cfg.get("catmaid_coord_unit", "nm")
            scale = np.asarray(cm_res, dtype=np.float64) if unit == "voxels" else np.ones(3, dtype=np.float64)

            with _no_pymaid_cache(rm):
                if mode == "skids":
                    skids = parse_int_list(query)
                    if not skids:
                        raise ValueError("No valid numeric skeleton IDs provided.")
                else:
                    anns = [a.strip() for a in query.split(",") if a.strip()]
                    skids = list(map(int, pymaid.get_skids_by_annotation(anns, remote_instance=rm)))
                    if not skids:
                        raise RuntimeError(f"No CATMAID skeletons found for annotation(s): {query}")

                on_progress(f"Fetching {len(skids)} CATMAID skeleton(s)...")

                proj_cache = self.cache_dir / re.sub(r"[^A-Za-z0-9_.-]+", "_", proj)
                proj_cache.mkdir(parents=True, exist_ok=True)
                neurons: list[navis.TreeNeuron] = []
                to_fetch: list[int] = []

                for s in skids:
                    swc_file = proj_cache / f"{int(s)}.swc"
                    if not force_refresh and swc_file.exists():
                        try:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                nrn = navis.read_swc(str(swc_file))
                            nrn.id = int(s)
                            neurons.append(nrn)
                            continue
                        except Exception:
                            pass
                    to_fetch.append(int(s))

                if to_fetch:
                    fetched = _get_neurons_fast(rm, to_fetch, batch_size=40, progress_callback=on_progress)
                    for nrn in fetched:
                        neurons.append(nrn)
                        try:
                            navis.write_swc(nrn, str(proj_cache / f"{int(nrn.id)}.swc"))
                        except Exception:
                            pass

            rows = []
            for nrn in neurons:
                nodes = nrn.nodes
                if nodes.empty:
                    continue
                parent_set = set(nodes["parent_id"].dropna().astype(int).tolist())
                internal = nodes[nodes["node_id"].isin(parent_set) & (nodes["parent_id"] >= 0)]
                if len(internal) < min_nodes:
                    internal = nodes
                pts_nm = internal[["x", "y", "z"]].to_numpy(dtype=np.float64) * scale
                sub = pd.DataFrame({
                    "skeleton_id": int(nrn.id),
                    "node_id": internal["node_id"].astype(int).to_numpy(),
                    "x": internal["x"].to_numpy(dtype=np.float64),
                    "y": internal["y"].to_numpy(dtype=np.float64),
                    "z": internal["z"].to_numpy(dtype=np.float64),
                    "x_nm": pts_nm[:, 0],
                    "y_nm": pts_nm[:, 1],
                    "z_nm": pts_nm[:, 2],
                })
                rows.append(sub)

            if not rows:
                raise RuntimeError("Loaded CATMAID skeletons contained 0 usable nodes.")

            all_df = pd.concat(rows, ignore_index=True)
            on_progress(f"Mapping {len(all_df)} CATMAID internal nodes to CAVE roots...")

            mapped = retry_call(
                lambda: map_nodes_to_cave(
                    all_df,
                    cave_client,
                    catmaid_resolution_nm=cm_res,
                    cave_resolution_nm=cave_res,
                    catmaid_coord_unit=unit,
                ),
                stage="CAVE map_nodes_to_cave",
                progress_callback=on_progress,
            )
            mapped = mapped[mapped["root_id"].notna() & (mapped["root_id"].astype(np.int64) > 0)].copy()
            mapped["root_id"] = mapped["root_id"].astype(np.int64)
            mapped["skeleton_id"] = mapped["skeleton_id"].astype(np.int64)

            # Detect false merges (1 CAVE root -> >1 CATMAID skeleton)
            splits: list[dict] = []
            for rid, grp in mapped.groupby("root_id"):
                skid_counts = grp.groupby("skeleton_id").size().sort_values(ascending=False)
                valid_skids = [int(s) for s, cnt in skid_counts.items() if int(cnt) >= min_nodes]
                if len(valid_skids) < 2:
                    continue
                src_skid = valid_skids[0]
                sink_skids = valid_skids[1:]
                src_pts = grp[grp["skeleton_id"] == src_skid][["x_nm", "y_nm", "z_nm"]].to_numpy(dtype=float).tolist()
                sink_pts = grp[grp["skeleton_id"].isin(sink_skids)][["x_nm", "y_nm", "z_nm"]].to_numpy(dtype=float).tolist()
                splits.append({
                    "approve": True,
                    "target_root_id": str(int(rid)),
                    "source_skid": src_skid,
                    "sink_skids": ",".join(map(str, sink_skids)),
                    "source_nodes": int(len(src_pts)),
                    "sink_nodes": int(len(sink_pts)),
                    "source_coords_nm": src_pts[:60],
                    "sink_coords_nm": sink_pts[:60],
                })

            # Detect false splits (1 CATMAID skeleton -> >1 CAVE root)
            merges: list[dict] = []
            clean_count = 0
            for skid, grp in mapped.groupby("skeleton_id"):
                root_counts = grp.groupby("root_id").size().sort_values(ascending=False)
                valid_roots = [(int(r), int(cnt)) for r, cnt in root_counts.items() if int(cnt) >= min_nodes]
                if len(valid_roots) == 1:
                    clean_count += 1
                elif len(valid_roots) > 1:
                    prim_root, prim_cnt = valid_roots[0]
                    prim_pt = grp[grp["root_id"] == prim_root][["x_nm", "y_nm", "z_nm"]].iloc[0].to_numpy(dtype=float).tolist()
                    for frag_root, frag_cnt in valid_roots[1:]:
                        frag_pt = grp[grp["root_id"] == frag_root][["x_nm", "y_nm", "z_nm"]].iloc[0].to_numpy(dtype=float).tolist()
                        merges.append({
                            "approve": True,
                            "skeleton_id": int(skid),
                            "primary_root_id": str(prim_root),
                            "fragment_root_id": str(frag_root),
                            "primary_nodes": prim_cnt,
                            "fragment_nodes": frag_cnt,
                            "primary_coord_nm": prim_pt,
                            "fragment_coord_nm": frag_pt,
                        })

            summary = {
                "total_skeletons": int(len(neurons)),
                "clean_1to1_skeletons": clean_count,
                "planned_splits": len(splits),
                "planned_merges": len(merges),
            }
            with self._lock:
                self._splits = splits
                self._merges = merges
                self._summary = summary
                self._status = "ready"
                self._progress = ""
                self._message = (
                    f"Dry-run ready: {len(neurons)} skeleton(s), {len(splits)} planned split(s), {len(merges)} planned merge(s)."
                )
        except Exception as exc:
            with self._lock:
                self._status = "failed"
                self._progress = ""
                self._message = f"Plan failed: {exc}"

    def preview_single_split(self, d: dict) -> dict:
        proj = self._plan_project or self._active_project
        if not proj:
            raise ValueError("No active project selected.")
        cfg = self._get_project_cfg(proj)
        cave_client = self._build_cave_client(cfg)
        cave_res = np.asarray(cfg["cave_resolution_nm"], dtype=np.float64)

        rid = int(d["target_root_id"])
        src_vox = np.round(np.asarray(d["source_coords_nm"], dtype=np.float64) / cave_res).astype(np.int64)
        sink_vox = np.round(np.asarray(d["sink_coords_nm"], dtype=np.float64) / cave_res).astype(np.int64)

        res = cave_client.chunkedgraph.preview_split(
            root_id=rid,
            source_points=src_vox,
            sink_points=sink_vox,
            voxel_resolution=cave_res.tolist(),
        )
        supervoxels = res.get("supervoxels") or []
        valid = bool(res.get("illegal_split") is False or len(supervoxels) >= 2)
        center_vox = np.vstack([src_vox[:1], sink_vox[:1]]).mean(axis=0).astype(int).tolist()

        ngl_url = ""
        try:
            from nglui import statebuilder

            info = cave_client.info.get_datastack_info()
            img = statebuilder.ImageLayerConfig(info["aligned_volume"]["image_source"], name="EM")
            seg = statebuilder.SegmentationLayerConfig(
                info["segmentation_source"],
                name="Segmentation",
                selected_ids=[rid],
            )
            sb = statebuilder.StateBuilder([img, seg], resolution=cave_res.tolist())
            ngl_url = sb.render_state(return_as="url", ngl_url=info.get("viewer_site"))
        except Exception:
            viewer = cave_client.info.viewer_site() or "https://neuroglancer-demo.appspot.com"
            state_obj = {
                "position": center_vox,
                "layers": [
                    {
                        "type": "segmentation",
                        "source": cave_client.info.segmentation_source(),
                        "segments": [str(rid)],
                        "name": "segmentation",
                    }
                ],
            }
            ngl_url = f"{viewer.rstrip('/')}/#!{urllib.parse.quote(json.dumps(state_obj))}"

        return {
            "split_valid": valid,
            "predicted_component_count": max(2, len(supervoxels)) if valid else 1,
            "neuroglancer_url": ngl_url,
        }

    def start_exec(self, d: dict) -> dict:
        proj = self._plan_project or self._active_project
        if not proj:
            raise ValueError("No active project selected.")
        cfg = self._get_project_cfg(proj)
        splits = [x for x in (d.get("splits") or []) if x.get("approve")]
        merges = [x for x in (d.get("merges") or []) if x.get("approve")]
        if not splits and not merges:
            raise ValueError("No splits or merges are checked for execution.")

        with self._lock:
            if self._status in ("loading", "executing"):
                raise RuntimeError("A CATMAID -> CAVE job is already running.")
            self._status = "executing"
            self._progress = f"Executing {len(splits)} split(s) and {len(merges)} merge(s) in CAVE..."
            self._audit = []

        t = threading.Thread(
            target=self._run_execute_worker,
            args=(proj, cfg, splits, merges),
            daemon=True,
        )
        t.start()
        return {"ok": True}

    def _run_execute_worker(self, proj: str, cfg: dict, splits: list[dict], merges: list[dict]) -> None:
        audit: list[dict] = []
        try:
            cave_client = self._build_cave_client(cfg)
            cave_res = np.asarray(cfg["cave_resolution_nm"], dtype=np.float64)

            for idx, sp in enumerate(splits, start=1):
                rid = int(sp["target_root_id"])
                with self._lock:
                    self._progress = f"Executing split {idx}/{len(splits)} on CAVE root {rid}..."
                try:
                    latest = cave_client.chunkedgraph.get_latest_roots(rid)
                    cur_rid = int(latest[0]) if len(latest) else rid
                    src_vox = np.round(np.asarray(sp["source_coords_nm"], dtype=np.float64) / cave_res).astype(np.int64)
                    sink_vox = np.round(np.asarray(sp["sink_coords_nm"], dtype=np.float64) / cave_res).astype(np.int64)
                    res = cave_client.chunkedgraph.do_split(
                        root_id=cur_rid,
                        source_points=src_vox,
                        sink_points=sink_vox,
                        voxel_resolution=cave_res.tolist(),
                    )
                    op_id = str(res.get("operation_id", "")) if isinstance(res, dict) else ""
                    new_roots = res.get("new_root_ids", []) if isinstance(res, dict) else []
                    new_str = ",".join(map(str, new_roots))
                    audit.append({
                        "action": "SPLIT",
                        "status": "SUCCESS",
                        "skeleton_id": sp.get("source_skid", ""),
                        "old_root_id": str(cur_rid),
                        "new_root_ids": new_str,
                        "operation_id": op_id,
                        "error": "",
                    })
                    store.record_change(
                        system="CAVE",
                        project=proj,
                        target=f"SKID {sp.get('source_skid')} vs {sp.get('sink_skids')}",
                        action="SPLIT",
                        before_ids=str(cur_rid),
                        after_ids=new_str,
                        operation_id=op_id,
                        summary=f"Split false merge on root {cur_rid}",
                    )
                except Exception as exc:
                    audit.append({
                        "action": "SPLIT",
                        "status": "FAILED",
                        "skeleton_id": sp.get("source_skid", ""),
                        "old_root_id": str(rid),
                        "new_root_ids": "",
                        "operation_id": "",
                        "error": str(exc),
                    })

            for idx, mg in enumerate(merges, start=1):
                skid = int(mg["skeleton_id"])
                r1 = int(mg["primary_root_id"])
                r2 = int(mg["fragment_root_id"])
                with self._lock:
                    self._progress = f"Executing merge {idx}/{len(merges)} for SKID {skid}..."
                try:
                    lat1 = cave_client.chunkedgraph.get_latest_roots(r1)
                    lat2 = cave_client.chunkedgraph.get_latest_roots(r2)
                    cur_r1 = int(lat1[0]) if len(lat1) else r1
                    cur_r2 = int(lat2[0]) if len(lat2) else r2
                    if cur_r1 == cur_r2:
                        audit.append({
                            "action": "MERGE",
                            "status": "SKIPPED (Already merged)",
                            "skeleton_id": skid,
                            "old_root_id": f"{cur_r1},{cur_r2}",
                            "new_root_ids": str(cur_r1),
                            "operation_id": "",
                            "error": "",
                        })
                        continue
                    p1_vox = np.round(np.asarray(mg["primary_coord_nm"], dtype=np.float64) / cave_res).astype(np.int64)
                    p2_vox = np.round(np.asarray(mg["fragment_coord_nm"], dtype=np.float64) / cave_res).astype(np.int64)
                    res = cave_client.chunkedgraph.do_merge(
                        supervoxels=None,
                        coords=[p1_vox.tolist(), p2_vox.tolist()],
                        voxel_resolution=cave_res.tolist(),
                    )
                    op_id = str(res.get("operation_id", "")) if isinstance(res, dict) else ""
                    new_roots = res.get("new_root_ids", []) if isinstance(res, dict) else []
                    new_str = ",".join(map(str, new_roots))
                    audit.append({
                        "action": "MERGE",
                        "status": "SUCCESS",
                        "skeleton_id": skid,
                        "old_root_id": f"{cur_r1},{cur_r2}",
                        "new_root_ids": new_str,
                        "operation_id": op_id,
                        "error": "",
                    })
                    store.record_change(
                        system="CAVE",
                        project=proj,
                        target=f"SKID {skid}",
                        action="MERGE",
                        before_ids=f"{cur_r1},{cur_r2}",
                        after_ids=new_str,
                        operation_id=op_id,
                        summary=f"Merged CAVE fragments for SKID {skid}",
                    )
                except Exception as exc:
                    audit.append({
                        "action": "MERGE",
                        "status": "FAILED",
                        "skeleton_id": skid,
                        "old_root_id": f"{r1},{r2}",
                        "new_root_ids": "",
                        "operation_id": "",
                        "error": str(exc),
                    })

            with self._lock:
                self._audit = audit
                self._status = "done"
                self._progress = ""
                self._message = f"Completed execution: {len(audit)} operation(s) processed."
        except Exception as exc:
            with self._lock:
                self._audit = audit
                self._status = "failed"
                self._progress = ""
                self._message = f"Execution failed: {exc}"
