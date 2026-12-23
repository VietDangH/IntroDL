"""Serve the length-extrapolation demo: the static page plus a local JSON inference API.

    python web/server.py                    # http://127.0.0.1:8057
    python web/server.py --port 9000 --checkpoints D:/path/to/selected
    python web/server.py --snapshot         # rewrite web/static/data/snapshot.js and exit

The API runs the nine published checkpoints through the study's own code (see
engine.py). Without the prepared corpus or the checkpoints the page still opens
and shows the precomputed study results; the live tools then explain what is missing.
"""
import argparse
import datetime
import json
import sys
import threading
import traceback
import webbrowser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
STATIC = WEB / "static"
SNAPSHOT = STATIC / "data" / "snapshot.js"
DOCS = {f"/docs/{name}": ROOT / "docs" / name
        for name in ("report.pdf", "slides.pdf", "metrics.csv", "measurements.json")}
MAX_BODY = 256 * 1024
DEFAULT_CORPUS = ROOT / "code" / "artifacts" / "wikitext2.pt"
DEFAULT_CHECKPOINTS = ROOT / "archived" / "drive-selected"


class State:
    engine = None
    error = None
    errors = None   # the engine module, once imported
    starting = True


def status():
    if State.engine is None:
        return {"live": False, "starting": State.starting,
                "reason": State.error or "Loading PyTorch, the corpus and the tokenizer"}
    return State.engine.status()


class Handler(SimpleHTTPRequestHandler):
    server_version = "Topic57Demo/1.0"
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript; charset=utf-8",
                      ".css": "text/css; charset=utf-8", ".html": "text/html; charset=utf-8",
                      ".csv": "text/csv; charset=utf-8", ".json": "application/json"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC), **kwargs)

    def log_message(self, fmt, *args):
        if self.path.startswith("/api/score") or (args and str(args[1])[:1] in "45"):
            sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def send_json(self, value, code=HTTPStatus.OK):
        body = json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path.startswith("/api/"):
            return self.api("GET", url, {})
        if url.path in DOCS:
            path = DOCS[url.path]
            if not path.exists():
                return self.send_json({"error": f"{path.name} is not in docs/"}, HTTPStatus.NOT_FOUND)
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", self.guess_type(path.name))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return None
        return super().do_GET()

    def do_POST(self):
        url = urlparse(self.path)
        if not url.path.startswith("/api/"):
            return self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            return self.send_json({"error": "Request too large"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self.send_json({"error": "The request body is not valid JSON"}, HTTPStatus.BAD_REQUEST)
        if not isinstance(body, dict):
            return self.send_json({"error": "The request body must be a JSON object"}, HTTPStatus.BAD_REQUEST)
        return self.api("POST", url, body)

    def api(self, method, url, body):
        route = (method, url.path)
        if route == ("GET", "/api/status"):
            return self.send_json(status())
        engine = State.engine
        if engine is None:
            return self.send_json({"error": State.error or "Live inference is starting"},
                                  HTTPStatus.SERVICE_UNAVAILABLE)
        errors = State.errors
        try:
            if route == ("GET", "/api/articles"):
                split = parse_qs(url.query).get("split", ["validation"])[0]
                return self.send_json({"split": split, "articles": engine.articles(split)})
            if route == ("POST", "/api/sample"):
                return self.send_json(engine.describe(engine.sample(body.get("sample"))))
            if route == ("POST", "/api/score"):
                sample = engine.sample(body.get("sample"))
                conditions = body.get("conditions") or errors.CONDITIONS
                if not isinstance(conditions, list) or not all(isinstance(c, str) for c in conditions):
                    raise errors.SampleError("Conditions must be a list of names")
                return self.send_json(engine.score(sample, body.get("family"), body.get("seed", "all"),
                                                   conditions, int(body.get("k", 10))))
        except errors.SampleError as error:
            return self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        except errors.MissingCheckpoint as error:
            return self.send_json({"error": str(error)}, HTTPStatus.SERVICE_UNAVAILABLE)
        except Exception as error:  # report, keep serving
            traceback.print_exc()
            return self.send_json({"error": f"{type(error).__name__}: {error}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
        return self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)


def start_engine(args):
    try:
        import engine as module
        State.errors = module
        State.engine = module.Engine(args.corpus, args.checkpoints, args.device)
    except Exception as error:
        State.error = f"{type(error).__name__}: {error}"
        print("Live inference unavailable:", State.error, file=sys.stderr)
        return None
    finally:
        State.starting = False
    ready = State.engine.status()
    missing = [k for k, v in ready["checkpoints"].items() if v == "missing"]
    print(f"Corpus verified; {9 - len(missing)} of 9 checkpoints found in {args.checkpoints}", flush=True)
    if missing:
        print("Missing:", ", ".join(missing), file=sys.stderr)
    if args.preload:
        State.engine.preload()
        print("Checkpoints loaded:", State.engine.status()["ready"], "of 9", flush=True)
    return State.engine


def snapshot(args):
    """Save real model outputs for the report's case targets, for use without the server."""
    sys.path.insert(0, str(WEB))
    import engine as module
    from build_data import CASES
    engine = module.Engine(args.corpus, args.checkpoints, args.device)
    samples, worst = {}, 0.0
    for case in CASES:
        sample = engine.sample({"kind": "wikitext", "split": "validation",
                                "article": case["article"], "target": case["target"]})
        scores = {family: engine.score(sample, family, "all", module.CONDITIONS, k=6)
                  for family in module.FAMILIES}
        cells = scores[module.OWNER[case["policy"]]]["policies"][case["policy"]]
        delta = cells["512"]["nll"] - cells["256"]["nll"]
        worst = max(worst, abs(delta - case["delta"]))
        print(f"{case['policy']:10s} {case['rank']:6s} {sample.key:20s} delta {delta:+.3f} "
              f"(report {case['delta']:+.3f})", flush=True)
        samples[sample.key] = {"info": engine.describe(sample), "scores": scores}
    if worst > 5e-4:
        sys.exit(f"Snapshot disagrees with the report's case table by {worst:.4f} nats; not written")
    payload = {"created": datetime.date.today().isoformat(), "device": str(engine.device),
               "torch": engine.status()["torch"], "seed": "all", "k": 6,
               "report_check": {"cases": len(CASES), "max_abs_delta_difference": worst}, "samples": samples}
    SNAPSHOT.write_text("// Generated by `python web/server.py --snapshot` from the nine published checkpoints.\n"
                        "// Real model outputs for the report's case targets, shown when the live server is not running.\n"
                        f"window.SNAPSHOT = {json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))};\n",
                        encoding="utf8")
    print(f"Wrote {SNAPSHOT.relative_to(ROOT)} ({SNAPSHOT.stat().st_size / 1024:.0f} KB); "
          f"largest difference from the report's case table {worst:.5f} nats")


def main():
    sys.path.insert(0, str(WEB))
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # Windows consoles may not encode every symbol
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8057)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="prepared wikitext2.pt")
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_CHECKPOINTS,
                        help="folder with SEED-METHOD.pt files (default archived/drive-selected)")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--no-preload", dest="preload", action="store_false",
                        help="load each checkpoint on first use instead of at start-up")
    parser.add_argument("--open", action="store_true", help="open the page in a browser")
    parser.add_argument("--snapshot", action="store_true", help="refresh the offline snapshot and exit")
    args = parser.parse_args()
    if args.snapshot:
        return snapshot(args)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    url = f"http://{args.host}:{args.port}/"
    print(f"Serving {STATIC.relative_to(ROOT)} at {url}  (Ctrl+C to stop)", flush=True)
    threading.Thread(target=start_engine, args=(args,), daemon=True).start()
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
