"""Fine-tune a German transformer for hospital IT ticket categorisation (GPU: Kaggle/Colab).

Two stages:
  Stage 1 – general German IT-ticket language (transfer data, scripts/prepare_data.py --with_transfer):
    python scripts/train.py stage1 --model ikim-uk-essen/geberta-base --output runs/geberta/stage1

  Stage 2 – hospital domain: train on hospital_train (augmented), early stopping on hospital_val
  (NOT augmented), calibrate + choose the decision policy on hospital_val, then evaluate ONCE on
  hospital_test and on the reliability sets:
    python scripts/train.py stage2 --model runs/geberta/stage1/model --output runs/geberta/stage2

  Cross-validation (5 grouped folds over train+val; the test split is not used):
    python scripts/train.py cv --model runs/geberta/stage1/model --output runs/geberta/cv

  Recalibrate an already trained stage-2 model (new policy, same weights, no retraining):
    python scripts/train.py recalibrate --model runs/geberta/stage2_ce/model --output runs/geberta/stage2_ce --loss ce
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ktc.clinical_text import prepare_text  # noqa: E402
from ktc.data import augment_train  # noqa: E402
from ktc.evaluation import choose_policy, decision_summary, evaluate, reliability  # noqa: E402
from ktc.metrics import fit_temperature  # noqa: E402
from ktc.predictor import Policy, softmax  # noqa: E402
from scripts.prepare_data import LABELS, read_jsonl  # noqa: E402

L2I = {l: i for i, l in enumerate(LABELS)}
DATA = Path("data/processed")


def load_tokenizer(name: str):
    from transformers import AutoTokenizer, BertTokenizerFast
    try:
        return AutoTokenizer.from_pretrained(name)
    except (ValueError, OSError) as e:       # old BERT checkpoints that ship only vocab.txt
        if "gated" in str(e).lower():
            raise
        return BertTokenizerFast.from_pretrained(name, do_lower_case=False)


def load_model(name: str):
    from transformers import AutoModelForSequenceClassification
    return AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I,
        ignore_mismatched_sizes=True)


# --------------------------------------------------------------------------- losses (imbalance)
def make_trainer_class():
    from transformers import Trainer

    class ImbalanceTrainer(Trainer):
        """weighted_ce: rare classes cost more. focal: down-weights easy examples (gamma)."""

        def __init__(self, *args, loss_type="weighted_ce", class_weights=None, gamma=2.0, **kwargs):
            super().__init__(*args, **kwargs)
            self.loss_type, self.gamma, self.class_weights = loss_type, gamma, class_weights

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            w = self.class_weights.to(logits.device) if self.class_weights is not None else None
            if self.loss_type == "focal":
                logp_t = F.log_softmax(logits, -1).gather(1, labels[:, None]).squeeze(1)
                loss = -((1 - logp_t.exp()) ** self.gamma) * logp_t
                loss = (loss * w[labels] if w is not None else loss).mean()
            else:
                loss = F.cross_entropy(logits, labels, weight=w if self.loss_type == "weighted_ce" else None)
            return (loss, outputs) if return_outputs else loss

    return ImbalanceTrainer


def class_weights_from(labels: list[int]) -> torch.Tensor:
    counts = np.bincount(labels, minlength=len(LABELS)).astype(float)
    w = 1.0 / np.sqrt(np.maximum(counts, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    return {"accuracy": accuracy_score(labels, preds), "macro_f1": f1_score(labels, preds, average="macro")}


# --------------------------------------------------------------------------- data
def to_examples(rows: list[dict], augment_copies: int = 0, seed: int = 0) -> list[dict]:
    """Augmentation happens HERE, on the rows given (the training split only)."""
    texts, labels = [r["text"] for r in rows], [r["label"] for r in rows]
    if augment_copies:
        texts, labels, _ = augment_train(texts, labels, augment_copies, seed)
    out = []
    for t, l in zip(texts, labels):
        p = prepare_text(t)
        if p and l in L2I:
            out.append({"text": p, "labels": L2I[l]})
    return out


def predict_logits(model, tok, rows: list[dict], max_len: int) -> np.ndarray:
    texts = [prepare_text(r["text"]) or "[LEER]" for r in rows]
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i + 64], truncation=True, max_length=max_len, padding=True,
                      return_tensors="pt").to(model.device)
            out.append(model(**enc).logits.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(LABELS)))


# --------------------------------------------------------------------------- training
def fit(args, model_name: str, train_ex: list[dict], eval_ex: list[dict], out: Path):
    from datasets import Dataset
    from transformers import DataCollatorWithPadding, TrainingArguments, set_seed

    set_seed(args.seed)
    tok = load_tokenizer(model_name)
    model = load_model(model_name)
    enc = lambda b: tok(b["text"], truncation=True, max_length=args.max_len)  # noqa: E731
    ds_train = Dataset.from_list(train_ex).map(enc, batched=True)
    ds_eval = Dataset.from_list(eval_ex).map(enc, batched=True)
    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch, per_device_eval_batch_size=64, warmup_steps=0.1,
        weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="macro_f1",
        fp16=torch.cuda.is_available() and not args.no_fp16, logging_steps=20, report_to="none",
        seed=args.seed, use_cpu=not torch.cuda.is_available())
    trainer = make_trainer_class()(
        model=model, args=targs, train_dataset=ds_train, eval_dataset=ds_eval, processing_class=tok,
        data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics,
        loss_type=args.loss, gamma=args.gamma, class_weights=class_weights_from([e["labels"] for e in train_ex]))
    trainer.train()
    return trainer.model, tok, trainer.evaluate()


def stage1(args) -> None:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    train_ex = to_examples(read_jsonl(DATA / "transfer_train.jsonl"))
    eval_ex = to_examples(read_jsonl(DATA / "transfer_val.jsonl"))
    print(f"stage 1: train {len(train_ex)}  val {len(eval_ex)}")
    model, tok, val = fit(args, args.model, train_ex, eval_ex, out)
    model.save_pretrained(out / "model")
    tok.save_pretrained(out / "model")
    (out / "summary.json").write_text(json.dumps({"stage": 1, "val": val, "args": vars(args)}, indent=2, default=str))


def stage2(args) -> None:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    train, val, test = (read_jsonl(DATA / f"hospital_{s}.jsonl") for s in ("train", "val", "test"))
    train_ex = to_examples(train, args.augment_copies, args.seed)
    val_ex = to_examples(val)
    print(f"stage 2: train {len(train_ex)} (from {len(train)} tickets)  val {len(val_ex)}  "
          f"{dict(Counter(LABELS[e['labels']] for e in train_ex))}")
    model, tok, val_metrics = fit(args, args.model, train_ex, val_ex, out)
    model.save_pretrained(out / "model")
    tok.save_pretrained(out / "model")

    calibrate_and_evaluate(model, tok, args, out, val_metrics)


def calibrate_and_evaluate(model, tok, args, out: Path, val_metrics: dict) -> None:
    """Temperature + decision policy on the validation split only, then ONE evaluation on the
    test split and on the reliability sets (out-of-scope, ambiguous)."""
    val, test = (read_jsonl(DATA / f"hospital_{s}.jsonl") for s in ("val", "test"))
    lv = predict_logits(model, tok, val, args.max_len)
    y_val = np.array([L2I[r["label"]] for r in val])
    temperature = fit_temperature(lv, y_val)
    pv = softmax(lv / temperature)
    policy = choose_policy([r["label"] for r in val], pv, LABELS, args.target_accuracy,
                           review_budget=args.review_budget)
    policy = Policy(min_confidence=policy.min_confidence, min_margin=policy.min_margin, temperature=temperature)
    (out / "model" / "policy.json").write_text(json.dumps(policy.__dict__, indent=2))
    (out / "eval").mkdir(parents=True, exist_ok=True)
    np.save(out / "eval" / "val_probs.npy", pv)

    res = {}
    for name, rows in (("test", test),):
        p = softmax(predict_logits(model, tok, rows, args.max_len) / temperature)
        res[name] = evaluate(rows, p, LABELS, out / "eval", f"{out.name}_{name}", policy)
        np.save(out / "eval" / f"{name}_probs.npy", p)
    oos = read_jsonl(DATA / "out_of_scope.jsonl")
    amb = read_jsonl(DATA / "ambiguous.jsonl")
    p_oos = softmax(predict_logits(model, tok, oos, args.max_len) / temperature)
    p_amb = softmax(predict_logits(model, tok, amb, args.max_len) / temperature)
    np.save(out / "eval" / "oos_probs.npy", p_oos)
    np.save(out / "eval" / "amb_probs.npy", p_amb)
    rel = reliability(p_oos, amb, p_amb, LABELS, policy)
    summary = {"model": args.model, "loss": args.loss, "val": val_metrics, "policy": policy.__dict__,
               "review_budget": args.review_budget,
               "val_policy": decision_summary([r["label"] for r in val], pv, LABELS, policy),
               "test_macro_f1": res["test"]["macro_f1"], "test_macro_f1_ci95": res["test"]["macro_f1_ci95"],
               "test_accuracy": res["test"]["accuracy"], "test_by_style": res["test"]["by_style"],
               "test_policy": res["test"]["policy"], "reliability": rel, "args": vars(args)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(json.dumps({k: summary[k] for k in ("policy", "val_policy", "test_macro_f1", "test_macro_f1_ci95",
                                              "test_policy", "reliability")}, indent=2, ensure_ascii=False))


def recalibrate(args) -> None:
    """Re-run calibration + evaluation for an already trained stage-2 model (no retraining).
    --model points to <run>/model, --output to <run>."""
    from transformers import AutoModelForSequenceClassification
    out = Path(args.output)
    prev = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    tok = load_tokenizer(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    calibrate_and_evaluate(model, tok, args, out, prev.get("val", {}))


def cv(args) -> None:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    trainval = read_jsonl(DATA / "hospital_trainval.jsonl")
    scores = []
    for k in sorted({r["fold"] for r in trainval}):
        tr = [r for r in trainval if r["fold"] != k]
        va = [r for r in trainval if r["fold"] == k]
        model, tok, _ = fit(args, args.model, to_examples(tr, args.augment_copies, args.seed + k),
                            to_examples(va), out / f"fold{k}")
        pred = predict_logits(model, tok, va, args.max_len).argmax(-1)
        f1 = f1_score([L2I[r["label"]] for r in va], pred, average="macro")
        scores.append(float(f1))
        print(f"fold {k}: macro-F1 {f1:.3f}")
        del model
        torch.cuda.empty_cache()
    summary = {"cv_macro_f1_mean": float(np.mean(scores)), "cv_macro_f1_sd": float(np.std(scores)),
               "folds": scores, "args": vars(args)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"CV macro-F1 {np.mean(scores):.3f} ± {np.std(scores):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["stage1", "stage2", "cv", "recalibrate"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--augment_copies", type=int, default=15)
    ap.add_argument("--loss", choices=["ce", "weighted_ce", "focal"], default="weighted_ce")
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target_accuracy", type=float, default=0.97,
                    help="accuracy required on auto-routed VALIDATION tickets when choosing thresholds")
    ap.add_argument("--review_budget", type=float, default=0.10,
                    help="minimum share of VALIDATION tickets sent to human review (0 = off)")
    ap.add_argument("--no_fp16", action="store_true", help="use if the loss becomes NaN (DeBERTa + fp16)")
    args = ap.parse_args()
    defaults = {"stage1": (3, 3e-5), "stage2": (8, 2e-5), "cv": (8, 2e-5), "recalibrate": (8, 2e-5)}[args.mode]
    args.epochs = args.epochs or defaults[0]
    args.lr = args.lr or defaults[1]
    {"stage1": stage1, "stage2": stage2, "cv": cv, "recalibrate": recalibrate}[args.mode](args)


if __name__ == "__main__":
    main()
