"""Tests for the web demo.   python -m unittest web/test_web.py -v   (from the repository root)

The data tests always run. The engine and API tests need the prepared corpus
(code/artifacts/wikitext2.pt) and the nine checkpoints (archived/drive-selected);
without them they are skipped.
"""
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB))

import build_data  # noqa: E402
import server  # noqa: E402

HAVE_DATA = server.DEFAULT_CORPUS.exists() and len(list(server.DEFAULT_CHECKPOINTS.glob("*-*.pt"))) == 9


def page_data(name, variable):
    text = (WEB / "static" / "data" / name).read_text(encoding="utf8")
    start = text.index(f"window.{variable} = ") + len(f"window.{variable} = ")
    return json.loads(text[start:].rstrip().rstrip(";"))


class DataTest(unittest.TestCase):
    def test_report_tables_match_measurements(self):
        data = json.loads(build_data.SOURCE.read_text(encoding="utf8"))
        self.assertEqual(build_data.check(data), [])

    def test_page_data_is_current(self):
        study = page_data("study.js", "STUDY")
        import hashlib
        self.assertEqual(study["source"]["sha256"], hashlib.sha256(build_data.SOURCE.read_bytes()).hexdigest(),
                         "run python web/build_data.py")

    def test_snapshot_matches_case_table(self):
        snap = page_data("snapshot.js", "SNAPSHOT")
        owner = {"sinusoidal": "sinusoidal", "grid": "learned_absolute", "rope": "rope"}
        for case in build_data.CASES:
            sample = snap["samples"][f"validation:{case['article']}:{case['target']}"]
            cells = sample["scores"][owner[case["policy"]]]["policies"][case["policy"]]
            self.assertAlmostEqual(cells["512"]["nll"] - cells["256"]["nll"], case["delta"], delta=6e-4)
            self.assertEqual(sample["info"]["target_token"][1], case["token"])


@unittest.skipUnless(HAVE_DATA, "needs the prepared corpus and the nine checkpoints")
class EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import engine
        cls.module = engine
        cls.engine = engine.Engine(server.DEFAULT_CORPUS, server.DEFAULT_CHECKPOINTS)

    def sample(self, article, target, split="validation"):
        return self.engine.sample({"kind": "wikitext", "split": split, "article": article, "target": target})

    def test_rope_ignores_the_shift_and_learned_has_no_rows(self):
        response = self.engine.score(self.sample(13, 2304), "rope", 17, ("256", "B"))
        for policy in ("rope", "pi", "ntk"):
            cells = response["policies"][policy]
            self.assertLess(abs(cells["B"]["nll"] - cells["256"]["nll"]), 1e-4)
        learned = self.engine.score(self.sample(13, 2304), "learned_absolute", 17, ("256", "512", "B"))
        self.assertEqual(learned["policies"]["learned_absolute"]["512"]["status"], "unsupported")
        self.assertEqual(learned["policies"]["learned_absolute"]["B"]["status"], "unsupported")
        self.assertEqual(learned["policies"]["grid"]["B"]["status"], "ok")

    def test_condition_d_uses_the_study_prefix(self):
        # condition_input raises if its prefix differs from reproduction.diagnostics.perturb_prefix
        tokens, offset = self.engine.condition_input(self.sample(48, 1280), "D")
        self.assertEqual((len(tokens), offset), (512, 0))

    def test_short_history_is_unavailable(self):
        response = self.engine.score(self.sample(13, 300), "sinusoidal", 17, ("256", "512", "B"))
        cells = response["policies"]["sinusoidal"]
        self.assertEqual(cells["256"]["status"], "ok")
        self.assertEqual(cells["512"]["status"], "unavailable")
        self.assertEqual(cells["B"]["status"], "ok")

    def test_report_cases(self):
        for case in build_data.CASES[2::3]:  # the largest harm of each policy
            owner = self.module.OWNER[case["policy"]]
            response = self.engine.score(self.sample(case["article"], case["target"]), owner, "all", ("256", "512"))
            cells = response["policies"][case["policy"]]
            self.assertAlmostEqual(cells["512"]["nll"] - cells["256"]["nll"], case["delta"], delta=6e-4)

    def test_custom_text_matches_the_article(self):
        info = self.engine.describe(self.sample(13, 2304))
        text = "".join(piece for _, piece in info["window"]) + info["target_token"][1]
        custom = self.engine.sample({"kind": "custom", "text": text})
        self.assertEqual(custom.target_id, info["target_token"][0])
        with self.assertRaises(self.module.SampleError):
            self.engine.sample({"kind": "custom", "text": "   "})


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def get(self, path):
        with urllib.request.urlopen(self.base + path) as r:
            return r.status, r.read()

    def post(self, path, body):
        request = urllib.request.Request(self.base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    def test_static_page_and_status(self):
        status, body = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn(b"Position shift and context intervention lab", body)
        status, body = self.get("/api/status")
        self.assertEqual(status, 200)
        self.assertIn("live", json.loads(body))

    def test_errors_are_json(self):
        if server.State.engine is None:
            status, body = self.post("/api/score", {})
            self.assertEqual(status, 503)
        else:
            status, body = self.post("/api/score", {"sample": {"kind": "wikitext", "split": "nope"}, "family": "rope"})
            self.assertEqual(status, 400)
        self.assertIn("error", body)


if __name__ == "__main__":
    unittest.main()
