"""Collect all evaluations into results/results.md (the tables in the README).

    python scripts/compare_results.py --runs runs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def ci(r: list | None) -> str:
    return f"[{r[0]:.3f}, {r[1]:.3f}]" if r else "–"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/results.md")
    args = ap.parse_args()
    runs = Path(args.runs)
    L = ["## Category model (test split: 120 tickets, never used for training or thresholds)", "",
         "| Model | 5-fold grouped CV macro-F1 | Test macro-F1 [95 % CI] | Test accuracy | Auto-routed on test | Accuracy on auto-routed | Out-of-scope sent to review | Ambiguous: acceptable or review |",
         "|---|---|---|---|---|---|---|---|"]

    def row(name, cv_mean, cv_sd, s):
        pol, rel = s.get("policy") or s.get("test_policy") or {}, s.get("reliability", {})
        cv = f"{cv_mean:.3f} ± {cv_sd:.3f}" if cv_mean is not None else "–"
        L.append(f"| {name} | {cv} | {s['test_macro_f1']:.3f} {ci(s.get('test_macro_f1_ci95'))} | "
                 f"{s['test_accuracy']:.3f} | {pol.get('auto_rate', 0):.0%} | {pol.get('accuracy_on_auto')} | "
                 f"{rel.get('out_of_scope', {}).get('sent_to_review', 0):.0%} | "
                 f"{rel.get('ambiguous', {}).get('acceptable_or_review', 0):.0%} |")

    base = Path("results/baselines/summary.json")
    if base.exists():
        for name, s in json.loads(base.read_text()).items():
            row(f"{name} + LogReg", s["cv_macro_f1_mean"], s["cv_macro_f1_sd"], s)
    for f in sorted(runs.glob("*/stage2*/summary.json")):
        s = json.loads(f.read_text())
        cvf = f.parent.parent / "cv" / "summary.json"
        c = json.loads(cvf.read_text()) if cvf.exists() and f.parent.name == "stage2_weighted_ce" else {}
        row(f"{f.parent.parent.name} ({f.parent.name.replace('stage2_', '')})", c.get("cv_macro_f1_mean"),
            c.get("cv_macro_f1_sd"), s)

    for f in sorted(runs.glob("*/onnx/quantization_report.json")):
        L += ["", f"## Quantization – {f.parent.parent.name}", "",
              "| Variant | Size (MB) | Test macro-F1 | Latency (ms, 1 ticket, 2 CPU threads) |", "|---|---|---|---|"]
        for variant, r in json.loads(f.read_text()).items():
            L.append(f"| {variant} | {r['size_mb']} | {r['test_macro_f1']:.3f} | {r['latency_ms_single_ticket']} |")

    pr = Path("results/priority/summary.json")
    if pr.exists():
        L += ["", "## Priority rules (gold labels per labelling guidelines)", "",
              "| Rules | Split | Macro-F1 [95 % CI] | Exact | Within one level | Under-triage | Over-triage | Critical recall |",
              "|---|---|---|---|---|---|---|---|"]
        for k, s in json.loads(pr.read_text()).items():
            v, split = k.split("_", 1)
            L.append(f"| {v} | {split} (n={s['n']}) | {s['macro_f1']:.3f} {ci(s['macro_f1_ci95'])} | "
                     f"{s['exact_accuracy']:.2f} | {s['within_one_level']:.2f} | {s['under_triage_rate']:.2f} | "
                     f"{s['over_triage_rate']:.2f} | {s['critical_recall']:.2f} |")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
