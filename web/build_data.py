"""Write web/static/data/study.js from docs/measurements.json and the report.

Every aggregate number the demo shows is either read from the measurement
snapshot (docs/measurements.json, the file publish.py renders the report from)
or quoted below from the report source in docs/tex. Before writing, the script
recomputes the report's matched-test and block tables from the snapshot and
stops if any printed value disagrees, so the page cannot drift from the report.

Run from anywhere:  python web/build_data.py
"""
import hashlib
import json
import math
import statistics as st
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
SOURCE = ROOT / "docs" / "measurements.json"
OUT = WEB / "static" / "data" / "study.js"
LENGTHS = (128, 256, 384, 512)
SEEDS = (17, 29, 43)

# docs/tex/tables/test.tex: perplexity at 128/256/384/512, g_m (%) and its 95% interval.
TEST_TABLE = {
    "sinusoidal": ([116.18, 116.65, 207.58, 220.91], 89.38, [74.24, 106.95]),
    "learned_absolute": ([133.20, 133.04, None, None], None, None),
    "grid": ([138.86, 141.68, 144.52, 148.77], 5.00, [2.82, 7.20]),
    "rope": ([93.82, 93.24, 101.85, 121.43], 30.23, [26.66, 33.80]),
    "pi": ([118.89, 117.62, 117.79, 118.32], 0.59, [-0.22, 1.47]),
    "ntk": ([94.48, 93.28, 93.78, 99.41], 6.58, [5.07, 8.13]),
}
# docs/tex/tables/blocks.tex: perplexity of 256- and 512-token blocks and the change (%).
BLOCK_TABLE = {
    "sinusoidal": (116.96, 148.86, 27.28),
    "learned_absolute": (134.67, None, None),
    "grid": (142.97, 141.56, -0.99),
    "rope": (94.99, 98.51, 3.70),
}

# docs/tex/tables/cases.tex (validation, geometric mean over seeds; grid = learned model
# with its interpolated table at both lengths). Tokens keep their leading space.
CASES = [
    dict(policy="sinusoidal", rank="gain", article=33, target=960, token=" this", p256=1.63e-5, p512=0.001772, delta=-4.687),
    dict(policy="sinusoidal", rank="median", article=0, target=896, token=" night", p256=0.009215, p512=0.006074, delta=0.417),
    dict(policy="sinusoidal", rank="harm", article=13, target=2304, token="=", p256=0.9998, p512=2.38e-7, delta=15.251),
    dict(policy="grid", rank="gain", article=37, target=576, token=" time", p256=0.00286, p512=0.03074, delta=-2.375),
    dict(policy="grid", rank="median", article=13, target=640, token=" )", p256=0.6288, p512=0.6034, delta=0.041),
    dict(policy="grid", rank="harm", article=8, target=1024, token="=", p256=0.9432, p512=0.002405, delta=5.972),
    dict(policy="rope", rank="gain", article=16, target=512, token=" point", p256=1.12e-5, p512=1.95e-4, delta=-2.855),
    dict(policy="rope", rank="median", article=14, target=1664, token=" ,", p256=0.3471, p512=0.2929, delta=0.170),
    dict(policy="rope", rank="harm", article=48, target=1280, token=' "', p256=0.115, p512=5.62e-5, delta=7.623),
]

# Numbers printed in the report that the snapshot does not store (bootstrap intervals of
# derived contrasts, dataset counts, sensitivity and historical tables). Section numbers
# refer to docs/report.pdf.
REPORT = {
    "primary": {"mean": -0.374, "ci": [-0.464, -0.289], "sd": 0.039, "section": "6.1",
                "validation_original": -0.300, "validation_offgrid": -0.372},
    "grid_cost_256": {"mean": 0.063, "ci": [0.040, 0.086], "section": "6.1"},
    "pi_vs_rope_512": {"mean": -0.026, "ci": [-0.075, 0.024], "section": "7.2",
                       "note": "Two seeds improve and one worsens"},
    "ntk_vs_rope_512": {"mean": -0.200, "ci": [-0.222, -0.178], "section": "7.2",
                        "note": "Gain in all three seeds"},
    "ntk_vs_rope_256": {"mean": 0.0004, "ci": [-0.0073, 0.0081], "section": "7.2"},
    "selection": {"section": "7.2", "ntk_gain_512": 0.203, "ntk_cost_256_upper": 0.007,
                  "pi_gain_512": 0.064, "pi_cost_256": 0.201,
                  "rule": "Lower mean 512-token validation NLL than native RoPE by at least 0.005 nats in "
                          "every seed, with the upper end of the 95% interval of the 256-token cost below 0.01 nats."},
    "case_notes": {
        "sinusoidal/harm": "Condition B alone (the same 256 tokens moved to positions 256–511) accounts for "
                           "13.40 of the 15.25 nats.",
        "rope/harm": "The closing quotation mark after the episode title Exit Through the Kwik-E-Mart; every "
                     "seed loses more than six nats.",
        "rope/gain": "The word point in point guard, after a mention of Ohio Mr. Basketball.",
        "grid/harm": "A heading marker; the loss increase ranges from 1.59 to 9.13 nats across seeds.",
        "grid/gain": "The word time, after At the time of construction a.",
        "sinusoidal/gain": "The word this becomes about 100 times more likely.",
    },
    "medians": {"sinusoidal": 0.417, "grid": 0.041, "rope": 0.170},
    "corpus": [
        {"split": "Training", "articles": 600, "tokens": 2715760, "targets": 2715160},
        {"split": "Validation", "articles": 60, "tokens": 286282, "targets": 286222},
        {"split": "Test", "articles": 60, "tokens": 327854, "targets": 327794},
    ],
    "panels": {"validation": 1712, "test": 1626, "monitor": 1785, "articles": 60},
    "parameters": {"backbone": 16.94e6, "learned_table": 98304},
    "compute": {"training_minutes": 107.3, "test_minutes": 6.9, "gpu": "Tesla T4 (Google Colab)"},
    "beta2": [
        {"policy": "sinusoidal", "nll256": [4.703, 4.668], "nll512": [5.305, 5.322], "delta": [0.601, 0.654]},
        {"policy": "grid", "nll256": [4.897, 4.877], "nll512": [4.964, 4.938], "delta": [0.066, 0.062]},
        {"policy": "rope", "nll256": [4.463, 4.432], "nll512": [4.764, 4.833], "delta": [0.301, 0.402]},
    ],
    "historical": {
        "section": "Appendix C",
        "note": "Seed 17, earlier configuration (2,048 updates, peak 1e-4, AdamW β2 0.95, no dropout), "
                "validation only. Not comparable with the final results.",
        "rows": [
            {"method": "Sinusoidal", "ppl": [245.24, 257.00, 350.10, 362.13], "change": 40.91, "ci": [34.49, 48.41], "older_half": 49.20},
            {"method": "RoPE", "ppl": [199.84, 199.19, 201.92, 204.01], "change": 2.42, "ci": [1.62, 3.34], "older_half": 44.25},
            {"method": "NoPE", "ppl": [231.30, 233.88, 235.73, 237.13], "change": 1.39, "ci": [0.42, 2.38], "older_half": 46.54},
            {"method": "ALiBi", "ppl": [196.40, 195.77, 195.47, 195.41], "change": -0.18, "ci": [-0.32, -0.04], "older_half": 4.73},
        ],
    },
}


def ppl(values):
    return math.exp(st.fmean(values))


def check(data):
    """Recompute the report tables from the snapshot; return a list of mismatches."""
    problems = []
    test, blocks = data["matched"]["test"], data["blocks"]

    def same(label, value, printed, digits=2):
        if printed is not None and round(value, digits) != round(printed, digits):
            problems.append(f"{label}: snapshot gives {value:.{digits + 2}f}, report prints {printed}")

    for policy, (row, change, interval) in TEST_TABLE.items():
        for length, printed in zip(LENGTHS, row):
            key = f"{policy}/{length}"
            if printed is None:
                if key in test:
                    problems.append(f"{key} should be unsupported")
                continue
            same(f"test {key}", ppl(test[key]), printed)
        if change is not None:
            gap = st.fmean(test[f"{policy}/512"]) - st.fmean(test[f"{policy}/256"])
            same(f"g_m {policy}", 100 * math.expm1(gap), change)
            for side, bound in zip(data["test_change_ci"][policy], interval):
                same(f"g_m interval {policy}", side, bound)
    for policy, (p256, p512, change) in BLOCK_TABLE.items():
        same(f"blocks {policy}/256", ppl(blocks[f"{policy}/256"]), p256)
        if p512 is not None:
            same(f"blocks {policy}/512", ppl(blocks[f"{policy}/512"]), p512)
            same(f"blocks change {policy}", 100 * (ppl(blocks[f"{policy}/512"]) / ppl(blocks[f"{policy}/256"]) - 1), change)
    deltas = [(test["rope/512"][i] - test["rope/256"][i]) - (test["sinusoidal/512"][i] - test["sinusoidal/256"][i])
              for i in range(len(SEEDS))]
    same("primary D", st.fmean(deltas), REPORT["primary"]["mean"], 3)
    same("primary SD", st.stdev(deltas), REPORT["primary"]["sd"], 3)
    effects = data["effects"]
    same("sinusoidal B-A", effects["sinusoidal"]["BA"]["mean"], 0.757, 3)
    same("rope C-B", effects["rope"]["CB"]["mean"], 0.301, 3)
    same("rope D-B", effects["rope"]["DB"]["mean"], 0.449, 3)
    same("grid C-A", effects["grid"]["CA"]["mean"], 0.066, 3)
    for name in ("ntk", "pi"):
        gap = st.fmean(test[f"{name}/512"]) - st.fmean(test["rope/256"])
        same(f"switch {name}", 100 * math.expm1(gap), {"pi": 26.90, "ntk": 6.61}[name])
    return problems


def main():
    raw = SOURCE.read_bytes()
    data = json.loads(raw)
    problems = check(data)
    if problems:
        sys.exit("The report and docs/measurements.json disagree:\n  " + "\n  ".join(problems))
    payload = {
        "source": {"file": "docs/measurements.json", "sha256": hashlib.sha256(raw).hexdigest()},
        "measurements": data,
        "report": REPORT,
        "cases": CASES,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, indent=1, ensure_ascii=False, allow_nan=False)
    OUT.write_text("// Generated by web/build_data.py from docs/measurements.json and the report. Do not edit.\n"
                   f"window.STUDY = {body};\n", encoding="utf8")
    print(f"Wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.1f} KB); all report checks passed")


if __name__ == "__main__":
    main()
