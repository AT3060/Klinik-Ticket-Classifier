"""Build all training/evaluation files, leak-free.

    python scripts/prepare_data.py                      # hospital splits + CV folds (no download)
    python scripts/prepare_data.py --with_transfer      # + stage-1 transfer data (downloads ~20 MB)

Hospital data (data/hospital/tickets.jsonl, 600 tickets):
    1. groups  = explicit incident groups  ∪  near-duplicates (char-4-gram cosine >= 0.55)
    2. split   = stratified by category, by GROUP: 65 % train / 15 % validation / 20 % test
    3. folds   = 5-fold stratified group CV over train+validation (test is never touched)
    4. checks  = no group in two splits, no near-duplicate across splits, label balance
Augmentation is NOT done here; scripts/train.py augments the training split only.

Outputs in data/processed/:
    hospital_train.jsonl  hospital_val.jsonl  hospital_test.jsonl
    hospital_trainval.jsonl (with a "fold" field, for cross-validation)
    split_report.json
    transfer_train.jsonl  transfer_val.jsonl   (with --with_transfer)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ktc.data import find_groups, grouped_split, leakage_report  # noqa: E402

LABELS = ["Hardware", "Software/Kliniksystem", "Access/Identity", "Netzwerk"]
GROUP_THRESHOLD = 0.55

# ---------------------------------------------------------------------------- transfer data
TOBI_CSV = "hf://datasets/Tobi-Bueck/customer-support-tickets/aa_dataset-tickets-multi-lang-5-2-50-version.csv"
OFF_TOPIC_QUEUES = {"Billing and Payments", "Sales and Pre-Sales", "Returns and Exchanges", "Human Resources"}
TAG_MAP = {
    "Hardware": ["hardware", "printer", "device", "equipment", "driver", "peripheral", "monitor",
                 "keyboard", "mouse", "battery", "audio", "scanner", "laptop", "disk", "ssd"],
    "Netzwerk": ["network", "connectivity", "vpn", "wifi", "wi-fi", "wlan", "router", "firewall",
                 "dns", "internet", "bandwidth", "latency", "bluetooth"],
    "Access/Identity": ["account", "login", "password", "authentication", "access", "permission",
                        "identity", "mfa", "2fa", "credential", "sso", "authorization", "user management"],
    "Software/Kliniksystem": ["bug", "software", "crash", "update", "application", "error", "database",
                              "integration", "api", "synchronization", "data", "saas", "emr", "pacs"],
}
GERMAN_HINT = re.compile(r"[äöüß]|\b(der|die|das|nicht|kein|mit|und|bei|für|im|ist|zur?|vom)\b", re.I)


def tag_to_label(tag) -> str | None:
    if not isinstance(tag, str):
        return None
    t = tag.lower()
    return next((label for label, keys in TAG_MAP.items() if any(k in t for k in keys)), None)


def label_row(row: pd.Series) -> str | None:
    """First mapped tag wins; drop the ticket if its two strongest tags disagree (label noise)."""
    mapped = [m for m in map(tag_to_label, [row.get(f"tag_{i}") for i in range(1, 5)]) if m]
    if not mapped or len(set(mapped[:2])) > 1:
        return None
    return mapped[0]


def load_transfer(csv_path: str, per_class: int, seed: int) -> list[dict]:
    df = pd.read_csv(csv_path)
    df = df[(df["language"] == "de") & (~df["queue"].isin(OFF_TOPIC_QUEUES))].copy()
    df["label"] = df.apply(label_row, axis=1)
    df = df.dropna(subset=["label", "body"])
    rows = []
    for _, r in df.iterrows():
        subject = r["subject"] if isinstance(r["subject"], str) else ""
        rows.append({"text": f"{subject}. {r['body']}".strip(". "), "label": r["label"], "source": "tobi_full"})
        if subject and GERMAN_HINT.search(subject):   # one-liner view, like hospital tickets
            rows.append({"text": subject, "label": r["label"], "source": "tobi_subject"})
    random.Random(seed).shuffle(rows)
    capped, count = [], Counter()
    for r in rows:
        if count[r["label"]] < per_class:
            capped.append(r)
            count[r["label"]] += 1
    return capped


# ---------------------------------------------------------------------------- io
def read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def dist(rows, key) -> dict:
    return dict(sorted(Counter(r[key] for r in rows).items()))


# ---------------------------------------------------------------------------- main
def build_hospital(src: Path, out: Path, seed: int, folds: int) -> dict:
    rows = read_jsonl(src / "tickets.jsonl")
    texts = [r["text"] for r in rows]
    gids = find_groups(texts, GROUP_THRESHOLD, explicit=[r["group"] for r in rows])
    for r, g in zip(rows, gids):
        r["split_group"] = g

    sp = grouped_split([r["label"] for r in rows], gids, test_frac=0.20, val_frac=0.15, seed=seed)
    parts = {"train": [rows[i] for i in sp.train], "val": [rows[i] for i in sp.val],
             "test": [rows[i] for i in sp.test]}

    # cross-validation folds over train+val, by group
    trainval = parts["train"] + parts["val"]
    skf = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(skf.split(trainval, [r["label"] for r in trainval],
                                           [r["split_group"] for r in trainval])):
        for i in idx:
            trainval[i]["fold"] = k

    # ---- checks
    groups = {name: {r["split_group"] for r in p} for name, p in parts.items()}
    assert not (groups["train"] & groups["test"]) and not (groups["val"] & groups["test"]) \
        and not (groups["train"] & groups["val"]), "a group is split across sets"
    leak_test = leakage_report([r["text"] for r in trainval], [r["text"] for r in parts["test"]], GROUP_THRESHOLD)
    leak_val = leakage_report([r["text"] for r in parts["train"]], [r["text"] for r in parts["val"]], GROUP_THRESHOLD)
    assert leak_test["n_above_threshold"] == 0 and leak_val["n_above_threshold"] == 0, "near-duplicate leak"

    for name, p in parts.items():
        write_jsonl(p, out / f"hospital_{name}.jsonl")
    write_jsonl(trainval, out / "hospital_trainval.jsonl")
    for extra in ("out_of_scope", "ambiguous"):
        write_jsonl(read_jsonl(src / f"{extra}.jsonl"), out / f"{extra}.jsonl")

    report = {
        "n_tickets": len(rows), "n_groups": len(set(gids)), "group_threshold": GROUP_THRESHOLD,
        "multi_ticket_groups": sum(1 for g, n in Counter(gids).items() if n > 1),
        "splits": {name: {"n": len(p), "labels": dist(p, "label"), "priority": dist(p, "priority"),
                          "style": dist(p, "style")} for name, p in parts.items()},
        "cv_folds": {k: dist([r for r in trainval if r["fold"] == k], "label") for k in range(folds)},
        "max_similarity_test_vs_trainval": leak_test["max_similarity"],
        "max_similarity_val_vs_train": leak_val["max_similarity"],
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/hospital")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--with_transfer", action="store_true")
    ap.add_argument("--tobi_csv", default=TOBI_CSV)
    ap.add_argument("--per_class", type=int, default=2500)
    args = ap.parse_args()
    out = Path(args.out)

    report = build_hospital(Path(args.src), out, args.seed, args.folds)
    if args.with_transfer:
        transfer = load_transfer(args.tobi_csv, args.per_class, args.seed)
        tr, va = train_test_split(transfer, test_size=0.1, random_state=args.seed,
                                  stratify=[r["label"] for r in transfer])
        hospital = {re.sub(r"\W+", " ", r["text"].lower()).strip() for r in read_jsonl(out / "hospital_test.jsonl")}
        tr = [r for r in tr if re.sub(r"\W+", " ", r["text"].lower()).strip() not in hospital]
        write_jsonl(tr, out / "transfer_train.jsonl")
        write_jsonl(va, out / "transfer_val.jsonl")
        report["transfer"] = {"train": dist(tr, "label"), "val": dist(va, "label")}
    (out / "split_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != "cv_folds"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
