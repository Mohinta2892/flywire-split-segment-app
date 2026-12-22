"""The web server: the routes and the page. Start it with app.py."""
import base64, hmac, json, os, re, time
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

from autosplit import service as autosplit
from catmaid_cave_sync import service as catmaid
from lib import store

WEB_DIR = os.path.dirname(os.path.abspath(__file__))


def _read(name):
    with open(os.path.join(WEB_DIR, name), encoding="utf-8") as f:
        return f.read()


def _inline_fonts(text):
    def data(m):
        with open(os.path.join(WEB_DIR, "fonts", m.group(1)), "rb") as f:
            return "url(data:font/woff2;base64," + base64.b64encode(f.read()).decode() + ")"

    return re.sub(r"url\(fonts/([\w.-]+\.woff2)\)", data, text)


# One page, one request: stylesheet, fonts and script are inlined, so only "/" needs the token.
PAGE = _inline_fonts(_read("index.html").rstrip("\n").replace("/*style.css*/\n", _read("style.css"))).replace("/*app.js*/\n", _read("app.js"))

AUTOSPLIT_ROUTES = {
    "/api/start": lambda d: autosplit.start(d.get("sample"), d.get("root"), d.get("preview"), d.get("rounds", 1), d.get("hot", False)),
    "/api/act": lambda d: autosplit.act(d.get("id"), d.get("action"), d.get("pick")),
}
CATMAID_ROUTES = {
    "/api/catmaid/probe": catmaid.CatmaidService.probe_resolutions,
    "/api/catmaid/save_project": catmaid.CatmaidService.save_project,
    "/api/catmaid/plan": catmaid.CatmaidService.start_plan,
    "/api/catmaid/preview_split": catmaid.CatmaidService.preview_single_split,
    "/api/catmaid/execute": catmaid.CatmaidService.start_exec,
    "/api/catmaid/export_plan": catmaid.CatmaidService.start_export_plan,
    "/api/catmaid/export_execute": catmaid.CatmaidService.start_export_exec,
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass  # default logging would print the token

    def reply(self, code, body, ctype="application/json"):
        body = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def authorised(self, given):
        if given and hmac.compare_digest(given.encode(), store.TOKEN.encode()):
            return True
        self.reply(403, {"error": "Missing or wrong token"})
        return False

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            if self.authorised(parse_qs(url.query).get("token", [""])[0]):
                self.reply(200, PAGE, "text/html; charset=utf-8")
        elif url.path == "/help":
            if self.authorised(parse_qs(url.query).get("token", [""])[0]):
                try:
                    self.reply(200, _inline_fonts(store.help_page()), "text/html; charset=utf-8")
                except OSError:
                    self.reply(404, {"error": "The guide (end_user/guide.html) is missing"})
        elif url.path == "/api/state":
            if self.authorised(self.headers.get("X-Token", "")):
                with store.lock:
                    self.reply(
                        200,
                        {
                            "jobs": store.jobs,
                            "samples": list(store.SAMPLES),
                            "max_rounds": store.MAX_ROUNDS,
                            "now": time.time(),
                        },
                    )
        elif url.path == "/api/catmaid/state":
            if self.authorised(self.headers.get("X-Token", "")):
                self.reply(200, catmaid.get().public_state())
        elif url.path == "/api/changelog":
            if self.authorised(self.headers.get("X-Token", "")):
                with store.lock:
                    self.reply(200, {"entries": list(reversed(store.changelog))})
        elif url.path == "/api/changelog.csv":
            if self.authorised(parse_qs(url.query).get("token", [""])[0] or self.headers.get("X-Token", "")):
                csv_txt = store.changelog_as_csv().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="cave_catmaid_change_register.csv"')
                self.send_header("Content-Length", str(len(csv_txt)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(csv_txt)
        else:
            self.reply(404, {"error": "Not found"})

    def do_POST(self):
        if not self.authorised(self.headers.get("X-Token", "")):
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 2_000_000:
                raise ValueError
            d = json.loads(self.rfile.read(n))
        except ValueError:
            return self.reply(400, {"error": "Bad request"})

        path = urlparse(self.path).path
        if path in CATMAID_ROUTES:
            code, payload = catmaid.post(CATMAID_ROUTES[path], d)
        elif path in AUTOSPLIT_ROUTES:
            code, error = AUTOSPLIT_ROUTES[path](d)
            payload = {"error": error}
        else:
            return self.reply(404, {"error": "Not found"})
        self.reply(code, payload)
