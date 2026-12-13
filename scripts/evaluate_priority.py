"""Evaluate the priority RULES on their own, against the gold priority labels.

    python scripts/evaluate_priority.py

Rules v2 were tuned by reading errors on train+validation only, so the TEST split is the
honest number; train+validation is reported to show the gap. What matters most for a service desk:
    under-triage  rule priority LOWER than gold (a Critical ticket waiting in the Low queue)
    over-triage   rule priority HIGHER than gold (costs time, but is safe)
Writes results/priority/*.json, a confusion matrix and the list of under-triaged tickets
grouped by the rule that decided them.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ktc.clinical_text import prepare_text  # noqa: E402
from ktc.evaluation import plot_confusion  # noqa: E402
from ktc.metrics import bootstrap_ci, confusion, macro_f1, per_class  # noqa: E402
from ktc.priority import PRIORITIES, PriorityResult, explain_priority  # noqa: E402
from ktc.priority_v1 import rule_priority_v1  # noqa: E402
from scripts.prepare_data import read_jsonl  # noqa: E402


def run(rows: list[dict], name: str, out: Path, version: str = "v2") -> dict:
    if version == "v1":
        results = [PriorityResult(rule_priority_v1(prepare_text(r["text"])), "v1", []) for r in rows]
    else:
        results = [explain_priority(prepare_text(r["text"])) for r in rows]
    gold = np.array([r["priority"] for r in rows])
    pred = np.array([p.priority for p in results])
    rank = {p: i for i, p in enumerate(PRIORITIES)}
    diff = np.array([rank[p] - rank[g] for p, g in zip(pred, gold)])
    f1, lo, hi = bootstrap_ci(gold, pred, lambda a, b: macro_f1(a, b, PRIORITIES))
    crit = gold == "Critical"
    under = [{"id": r["id"], "text": r["text"], "gold": g, "rules": p.priority, "rule": p.rule}
             for r, g, p, d in zip(rows, gold, results, diff) if d < 0]
    res = {
        "name": name, "n": len(rows),
        "macro_f1": round(f1, 4), "macro_f1_ci95": [round(lo, 4), round(hi, 4)],
        "exact_accuracy": round(float((diff == 0).mean()), 4),
        "within_one_level": round(float((np.abs(diff) <= 1).mean()), 4),
        "under_triage_rate": round(float((diff < 0).mean()), 4),
        "over_triage_rate": round(float((diff > 0).mean()), 4),
        "critical_recall": round(float((pred[crit] == "Critical").mean()), 4) if crit.any() else None,
        "critical_missed_by_two_or_more_levels": int(((diff <= -2) & crit).sum()),
        "per_class": per_class(gold, pred, PRIORITIES),
        "confusion_matrix": {"labels": PRIORITIES, "rows_gold_cols_pred": confusion(gold, pred, PRIORITIES).tolist()},
        "deciding_rule_counts": dict(Counter(p.rule for p in results).most_common()),
        "under_triage_by_rule": dict(Counter(u["rule"] for u in under).most_common()),
        "under_triaged": under,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    plot_confusion(confusion(gold, pred, PRIORITIES), PRIORITIES, out / f"{name}_cm.png",
                   f"priority rules – {name} (macro-F1 {f1:.3f})")
    print(f"{name:10s} n={len(rows):3d}  macro-F1 {f1:.3f} [{lo:.3f},{hi:.3f}]  exact {res['exact_accuracy']:.2f}  "
          f"±1 {res['within_one_level']:.2f}  under {res['under_triage_rate']:.2f}  over {res['over_triage_rate']:.2f}  "
          f"Critical recall {res['critical_recall']}")
    return res


def main() -> None:
    d, out = Path("data/processed"), Path("results/priority")
    summary = {}
    for v in ("v1", "v2"):
        for split, path in (("test", d / "hospital_test.jsonl"), ("trainval", d / "hospital_trainval.jsonl")):
            r = run(read_jsonl(path), f"rules_{v}_{split}", out, v)
            summary[f"{v}_{split}"] = {k: r[k] for k in ("n", "macro_f1", "macro_f1_ci95", "exact_accuracy",
                                                          "within_one_level", "under_triage_rate",
                                                          "over_triage_rate", "critical_recall")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
