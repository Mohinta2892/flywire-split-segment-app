"""CAVE -> CATMAID: the dry-run and upload jobs. The work itself is in export/."""
import threading
import time
from typing import Any

from lib import store

from .export import build_cave_export_plan, execute_cave_export_plan
from .parsing import parse_int_list


class ExportJobs:
    """Part of CatmaidService."""

    def _init_export_jobs(self) -> None:
        # CAVE -> CATMAID export state
        self._export_status = "idle"
        self._export_progress = ""
        self._export_message = ""
        self._export_pct = 0.0
        self._export_started_at: float | None = None
        self._export_elapsed_sec: float | None = None
        self._export_plan: list[dict] = []
        self._export_bundle: dict | None = None
        self._export_audit: list[dict] = []
        self._export_project: str | None = None

    def start_export_plan(self, d: dict) -> dict:
        proj = str(d.get("project_name") or "").strip()
        cfg = self._get_project_cfg(proj)
        root_ids = parse_int_list(d.get("cave_roots"))
        if not root_ids:
            raise ValueError("Enter at least one valid numeric CAVE Root ID.")

        base_neuron_name = str(d.get("base_neuron_name") or "").strip()
        skeletor_method = str(d.get("skeletor_method") or "wavefront").strip().lower()
        min_twig_nm = float(d.get("min_twig_nm") if d.get("min_twig_nm") is not None else 1000.0)
        tip_trim_nm = float(d.get("tip_trim_nm") if d.get("tip_trim_nm") is not None else 100.0)
        resample_to_nm = float(d.get("resample_to_nm") if d.get("resample_to_nm") is not None else 160.0)
        search_annotations = str(d.get("search_annotations") or "").strip()
        cut_buffer_nm = float(d.get("cut_buffer_nm") if d.get("cut_buffer_nm") is not None else 400.0)
        slice_step = max(1, int(d.get("slice_step") if d.get("slice_step") is not None else 1))

        with self._lock:
            if self._export_status in ("loading", "executing"):
                raise RuntimeError("A CAVE -> CATMAID export job is already running.")
            self._export_status = "loading"
            self._export_progress = f"Starting export dry-run for {len(root_ids)} CAVE root(s)..."
            self._export_message = ""
            self._export_pct = 1.0
            self._export_started_at = time.time()
            self._export_elapsed_sec = None
            self._export_plan = []
            self._export_bundle = None
            self._export_audit = []
            self._export_project = proj
            self._active_project = proj

        t = threading.Thread(
            target=self._run_export_plan_worker,
            args=(
                proj,
                cfg,
                root_ids,
                base_neuron_name,
                search_annotations,
                cut_buffer_nm,
                slice_step,
                skeletor_method,
                min_twig_nm,
                tip_trim_nm,
                resample_to_nm,
            ),
            daemon=True,
        )
        t.start()
        return {"ok": True}

    def _run_export_plan_worker(
        self,
        proj: str,
        cfg: dict,
        root_ids: list[int],
        base_neuron_name: str,
        search_annotations: str,
        cut_buffer_nm: float,
        slice_step: int,
        skeletor_method: str,
        min_twig_nm: float,
        tip_trim_nm: float,
        resample_to_nm: float,
    ) -> None:
        def on_progress(msg: str, pct: float | None = None) -> None:
            with self._lock:
                self._export_progress = str(msg)
                if pct is not None:
                    self._export_pct = float(pct)

        try:
            cave_client = self._build_cave_client(cfg)
            rm = self._build_catmaid_instance(cfg)
            cave_res = tuple(float(x) for x in cfg["cave_resolution_nm"])
            cm_res = tuple(float(x) for x in cfg["catmaid_resolution_nm"])
            cm_unit = cfg.get("catmaid_coord_unit", "nm")

            kw: dict[str, Any] = {
                "cave_root_ids": root_ids,
                "cave_client": cave_client,
                "rm": rm,
                "cave_resolution_nm": cave_res,
                "catmaid_resolution_nm": cm_res,
                "catmaid_coord_unit": cm_unit,
                "base_neuron_name": base_neuron_name,
                "search_annotations": search_annotations,
                "cut_buffer_nm": cut_buffer_nm,
                "slice_step": slice_step,
                "skeletor_method": skeletor_method,
                "min_twig_nm": min_twig_nm,
                "tip_trim_nm": tip_trim_nm,
                "resample_to_nm": resample_to_nm,
                "progress_callback": on_progress,
            }

            plan_rows, bundle = build_cave_export_plan(**kw)

            with self._lock:
                elapsed = round(max(0.0, time.time() - (self._export_started_at or time.time())), 2)
                self._export_plan = plan_rows
                self._export_bundle = bundle
                self._export_status = "ready"
                self._export_pct = 100.0
                self._export_elapsed_sec = elapsed
                self._export_progress = ""
                self._export_message = f"Export plan ready for {len(plan_rows)} CAVE segment(s)."
        except Exception as exc:
            with self._lock:
                elapsed = round(max(0.0, time.time() - (self._export_started_at or time.time())), 2)
                self._export_status = "failed"
                self._export_elapsed_sec = elapsed
                self._export_progress = ""
                self._export_message = f"Export plan failed after {elapsed:.2f} s: {exc}"

    def start_export_exec(self, d: dict) -> dict:
        proj = self._export_project or self._active_project
        if not proj:
            raise ValueError("No active project selected.")
        cfg = self._get_project_cfg(proj)
        plan_rows = d.get("plan") or []
        approved = [r for r in plan_rows if r.get("approve")]
        if not approved:
            raise ValueError("Approve at least one CAVE segment row before exporting.")

        target_annotations = str(d.get("target_annotations") or "").strip()
        auto_stitch = bool(d.get("auto_stitch", False))

        with self._lock:
            if self._export_status in ("loading", "executing"):
                raise RuntimeError("A CAVE -> CATMAID export job is already running.")
            if not self._export_bundle:
                raise RuntimeError("Export bundle expired or missing. Rebuild the dry-run plan first.")
            bundle = self._export_bundle
            # Persist the user's current checkbox and name edits so state polls never reset them
            self._export_plan = [dict(r) for r in plan_rows]
            self._export_status = "executing"
            self._export_progress = f"Uploading {len(approved)} approved CAVE neuron(s) to CATMAID..."
            self._export_message = ""
            self._export_pct = 2.0
            self._export_started_at = time.time()
            self._export_elapsed_sec = None
            self._export_audit = []

        t = threading.Thread(
            target=self._run_export_execute_worker,
            args=(proj, cfg, plan_rows, bundle, target_annotations, auto_stitch),
            daemon=True,
        )
        t.start()
        return {"ok": True}

    def _run_export_execute_worker(
        self,
        proj: str,
        cfg: dict,
        plan_rows: list[dict],
        bundle: dict,
        target_annotations: str,
        auto_stitch: bool,
    ) -> None:
        def on_progress(msg: str, pct: float | None = None) -> None:
            with self._lock:
                self._export_progress = str(msg)
                if pct is not None:
                    self._export_pct = float(pct)

        try:
            rm = self._build_catmaid_instance(cfg)
            audit = execute_cave_export_plan(
                plan_rows=plan_rows,
                export_bundle=bundle,
                rm=rm,
                target_annotations=target_annotations,
                auto_stitch=auto_stitch,
                progress_callback=on_progress,
            )

            succeeded_roots: set[str] = set()
            for item in audit:
                ok = item.get("status") == "SUCCESS"
                if ok:
                    succeeded_roots.add(str(item.get("cave_root_id", "")))
                if ok or item.get("resulting_skids"):  # a failed export may still have uploaded some skeletons
                    store.record_change(
                        system="CATMAID",
                        project=proj,
                        target=f"CAVE {item.get('cave_root_id')}",
                        action="EXPORT_SKELETON",
                        before_ids=str(item.get("cave_root_id", "")),
                        after_ids=str(item.get("resulting_skids", "")),
                        operation_id="",
                        summary=(
                            ("" if ok else f"Export failed part-way ({item.get('details')}). ")
                            + f"Exported {item.get('fragment_names')} ({item.get('nodes_added')} nodes)"
                            + (f" [{item.get('annotations')}]" if item.get("annotations") else "")
                        ),
                    )

            with self._lock:
                elapsed = round(max(0.0, time.time() - (self._export_started_at or time.time())), 2)
                # Untick every row we tried: exporting a failed one again could upload what CATMAID did save
                tried = {str(x.get("cave_root_id", "")) for x in audit}
                for row in self._export_plan:
                    if str(row.get("cave_root_id", "")) in tried:
                        row["approve"] = False
                    if str(row.get("cave_root_id", "")) in succeeded_roots:
                        row["exported"] = True
                self._export_audit = audit
                self._export_status = "done"
                self._export_pct = 100.0
                self._export_elapsed_sec = elapsed
                self._export_progress = ""
                ok_cnt = sum(1 for x in audit if x.get("status") == "SUCCESS")
                self._export_message = f"Export complete: {ok_cnt}/{len(audit)} segment(s) uploaded to CATMAID."
        except Exception as exc:
            with self._lock:
                elapsed = round(max(0.0, time.time() - (self._export_started_at or time.time())), 2)
                self._export_status = "failed"
                self._export_elapsed_sec = elapsed
                self._export_progress = ""
                self._export_message = f"Export failed after {elapsed:.2f} s: {exc}"
