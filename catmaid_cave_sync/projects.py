"""Saved project profiles and the CAVE / CATMAID clients built from them."""
import contextlib
import inspect
import io
import json
import warnings
from typing import Any

import pymaid
from caveclient import CAVEclient

from .export.catmaid_matcher import _no_pymaid_cache
from .parsing import parse_res_triplet


class Projects:
    """Part of CatmaidService."""

    def _init_projects(self) -> None:
        self.proj_cfg_path = self.base_dir / ".cave_catmaid_config.json"
        self._projects: dict[str, dict] = self._load_projects()
        self._active_project: str | None = next(iter(self._projects.keys()), None)

    def _load_projects(self) -> dict[str, dict]:
        if not self.proj_cfg_path.exists():
            return {}
        try:
            raw = json.loads(self.proj_cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw.get("projects", raw) if "projects" in raw and isinstance(raw["projects"], dict) else raw
        except Exception:
            pass
        return {}

    def _save_projects(self) -> None:
        self.proj_cfg_path.write_text(json.dumps(self._projects, indent=2), encoding="utf-8")

    def _build_cave_client(self, cfg: dict) -> CAVEclient:
        ds = str(cfg.get("cave_datastack") or "").strip()
        srv = str(cfg.get("cave_server_address") or "").strip()
        if not ds:
            raise ValueError("CAVE Datastack is required.")
        return CAVEclient(datastack_name=ds, server_address=srv or None)

    def _build_catmaid_instance(self, cfg: dict) -> pymaid.CatmaidInstance:
        url = str(cfg.get("catmaid_url") or "").strip().split("?")[0].rstrip("/")
        pid = int(cfg.get("catmaid_project_id") or 0)
        token = str(cfg.get("catmaid_token") or "").strip()
        http_user = str(cfg.get("catmaid_http_user") or "").strip()
        http_pass = str(cfg.get("catmaid_http_password") or "").strip()
        if not url or pid <= 0:
            raise ValueError("CATMAID Server URL and Project ID are required.")
        if not token:
            raise ValueError("CATMAID API Token is required.")
        kw: dict[str, Any] = {
            "server": url,
            "api_token": token,
            "project_id": pid,
        }
        sig = inspect.signature(pymaid.CatmaidInstance)
        if "http_user" in sig.parameters and http_user:
            kw["http_user"] = http_user
        if "http_password" in sig.parameters and http_pass:
            kw["http_password"] = http_pass
        if "caching" in sig.parameters:
            kw["caching"] = False
        return pymaid.CatmaidInstance(**kw)

    def _get_project_cfg(self, project_name: str) -> dict:
        with self._lock:
            cfg = self._projects.get(project_name)
            if not cfg:
                raise ValueError(f"Project profile '{project_name}' is not configured yet.")
            return dict(cfg)

    def probe_resolutions(self, d: dict) -> dict:
        proj_name = str(d.get("project_name") or "").strip()
        existing = self._projects.get(proj_name, {}) if proj_name else {}
        merged = {
            "cave_datastack": d.get("cave_datastack") or existing.get("cave_datastack", ""),
            "cave_server_address": d.get("cave_server_address") or existing.get("cave_server_address", ""),
            "catmaid_url": d.get("catmaid_url") or existing.get("catmaid_url", ""),
            "catmaid_project_id": d.get("catmaid_project_id") or existing.get("catmaid_project_id", 15),
            "catmaid_token": d.get("catmaid_token") or existing.get("catmaid_token", ""),
            "catmaid_http_user": d.get("catmaid_http_user") or existing.get("catmaid_http_user", ""),
            "catmaid_http_password": (
                d.get("catmaid_http_password")
                or d.get("catmaid_http_pass")
                or existing.get("catmaid_http_password", "")
            ),
        }

        cave_client = self._build_cave_client(merged)
        cv_sig = inspect.signature(cave_client.info.segmentation_cloudvolume)
        sink = io.StringIO()
        with warnings.catch_warnings(), contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            warnings.simplefilter("ignore")
            cv = (
                cave_client.info.segmentation_cloudvolume(progress=False)
                if "progress" in cv_sig.parameters
                else cave_client.info.segmentation_cloudvolume()
            )
        cave_res = [float(x) for x in cv.resolution]

        rm = self._build_catmaid_instance(merged)
        stacks_out: list[dict] = []
        with _no_pymaid_cache(rm):
            stacks_url = rm.make_url(rm.project_id, "stacks")
            raw_stacks = rm.fetch(stacks_url)
            if isinstance(raw_stacks, list):
                for s in raw_stacks:
                    sid = s.get("id") or s.get("stack_id")
                    title = s.get("title") or f"Stack {sid}"
                    res_nm = None
                    try:
                        info = rm.fetch(rm.make_url(rm.project_id, "stack", sid, "info"))
                        r = info.get("resolution") if isinstance(info, dict) else None
                        if isinstance(r, dict) and all(k in r for k in ("x", "y", "z")):
                            res_nm = [float(r["x"]), float(r["y"]), float(r["z"])]
                        elif isinstance(r, (list, tuple)) and len(r) >= 3:
                            res_nm = [float(r[0]), float(r[1]), float(r[2])]
                    except Exception:
                        pass
                    stacks_out.append({
                        "stack_id": sid,
                        "title": title,
                        "resolution_nm": res_nm,
                    })

        return {
            "cave_resolution_nm": cave_res,
            "catmaid_stacks": stacks_out,
        }

    def save_project(self, d: dict) -> dict:
        name = str(d.get("project_name") or "").strip()
        if not name or name == "+ Custom Project":
            raise ValueError("Enter a valid Project Name before saving.")

        with self._lock:
            existing = dict(self._projects.get(name, {}))
            token = str(d.get("catmaid_token") or "").strip() or existing.get("catmaid_token", "")
            http_pass = (
                str(d.get("catmaid_http_password") or d.get("catmaid_http_pass") or "").strip()
                or existing.get("catmaid_http_password", "")
            )
            if not token:
                raise ValueError("CATMAID API Token is required.")

            cm_res = parse_res_triplet(d.get("catmaid_resolution_nm"), "CATMAID Resolution")
            cave_res = parse_res_triplet(d.get("cave_resolution_nm"), "CAVE Resolution")
            unit = str(d.get("catmaid_coord_unit") or "nm").strip().lower()
            if unit not in ("nm", "voxels"):
                unit = "nm"

            self._projects[name] = {
                "cave_datastack": str(d.get("cave_datastack") or "").strip(),
                "cave_server_address": str(d.get("cave_server_address") or "").strip(),
                "cave_resolution_nm": cave_res,
                "catmaid_url": str(d.get("catmaid_url") or "").strip().split("?")[0].rstrip("/"),
                "catmaid_project_id": int(d.get("catmaid_project_id") or 15),
                "catmaid_token": token,
                "catmaid_http_user": str(d.get("catmaid_http_user") or "").strip(),
                "catmaid_http_password": http_pass,
                "catmaid_resolution_nm": cm_res,
                "catmaid_coord_unit": unit,
            }
            self._active_project = name
            self._save_projects()
        return {"ok": True, "project_name": name}
