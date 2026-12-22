"""The CATMAID tab: one shared service object, and what the web routes call on it."""
import threading
import time
from pathlib import Path

from lib import store

from .export_jobs import ExportJobs
from .guided_edits import GuidedEdits
from .projects import Projects


class CatmaidService(Projects, GuidedEdits, ExportJobs):
    """Thread-safe state for the CATMAID tab. Each parent class holds one job."""

    def __init__(self, base_dir: str | Path | None = None):
        self.base_dir = Path(base_dir or store.ROOT_DIR)
        self.outputs_dir = self.base_dir / "outputs"
        self.cache_dir = self.outputs_dir / "catmaid_swc_cache"

        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._init_projects()
        self._init_guided_edits()
        self._init_export_jobs()

    def public_state(self) -> dict:
        default_srv = store.SERVER
        with self._lock:
            sanitized_projects: dict[str, dict] = {}
            for name, cfg in self._projects.items():
                sanitized_projects[name] = {
                    "cave_datastack": cfg.get("cave_datastack", ""),
                    "cave_server_address": cfg.get("cave_server_address", default_srv),
                    "cave_resolution_nm": cfg.get("cave_resolution_nm", []),
                    "catmaid_url": cfg.get("catmaid_url", ""),
                    "catmaid_project_id": cfg.get("catmaid_project_id", 15),
                    "catmaid_http_user": cfg.get("catmaid_http_user", ""),
                    "catmaid_resolution_nm": cfg.get("catmaid_resolution_nm", []),
                    "catmaid_coord_unit": cfg.get("catmaid_coord_unit", "nm"),
                    "has_token": bool(cfg.get("catmaid_token")),
                }

            running_sec = None
            if self._export_status in ("loading", "executing") and self._export_started_at is not None:
                running_sec = round(max(0.0, time.time() - self._export_started_at), 2)

            return {
                "sample_datastacks": dict(store.SAMPLES),
                "default_server": default_srv,
                "projects": sanitized_projects,
                "active_project": self._active_project,
                "status": self._status,
                "progress": self._progress,
                "message": self._message,
                "summary": self._summary,
                "splits": self._splits,
                "merges": self._merges,
                "audit": self._audit,
                "export_status": self._export_status,
                "export_progress": self._export_progress,
                "export_message": self._export_message,
                "export_pct": round(self._export_pct, 1),
                "export_running_sec": running_sec,
                "export_elapsed_sec": self._export_elapsed_sec,
                "export_plan": self._export_plan,
                "export_audit": self._export_audit,
                "changelog": store.changelog[::-1],
            }


_service: CatmaidService | None = None


def init(base_dir: str | Path | None = None) -> CatmaidService:
    global _service
    _service = CatmaidService(base_dir)
    return _service


def get() -> CatmaidService:
    return _service or init()


def post(method, d: dict) -> tuple[int, dict]:
    """Run one CatmaidService method for a POST route -> (http code, payload)."""
    try:
        return 200, method(get(), d)
    except ValueError as exc:
        return 400, {"error": str(exc)}
    except RuntimeError as exc:
        return 409, {"error": str(exc)}
    except Exception as exc:
        return 500, {"error": str(exc)}
