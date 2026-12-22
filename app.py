"""Entry point for Segment Splitter & CATMAID-Driven Proofreading. See README.md."""
import warnings
warnings.filterwarnings("ignore", message=".*Downcasting object dtype arrays.*", category=FutureWarning)

import argparse, os
from http.server import ThreadingHTTPServer

from lib import store
from web.server import Handler


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="anything but localhost sends the token and edits unencrypted")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--config", default=store.CONFIG_PATH, help="JSON file listing the samples and the CAVE server")
    a = ap.parse_args()
    if a.selftest:
        from tests.selftest import selftest
        selftest()
        raise SystemExit
    store.load_config(a.config)
    os.makedirs(os.path.dirname(store.STATE_PATH), exist_ok=True)
    store.load()
    store.load_changelog()
    s = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"Open: http://{a.host}:{s.server_address[1]}/?token={store.TOKEN}", flush=True)
    s.serve_forever()
