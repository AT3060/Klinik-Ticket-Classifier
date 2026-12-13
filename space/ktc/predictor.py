"""Inference: category model + decision policy + rule-based priority.

The model always answers with one of four categories, even for text that is not an IT
ticket at all. The decision policy turns raw probabilities into one of three outcomes:

    auto    confident enough to route automatically
    review  uncertain: top-1 probability or the margin to top-2 is too small,
            the ticket goes to a human with the model's suggestion attached
    invalid nothing usable left after preprocessing (empty, only digits, ...)

Thresholds are not guessed: scripts/choose_thresholds.py picks them on the
validation split and writes them into the model's metadata (ktc/registry.py).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from .clinical_text import prepare_text
from .priority import explain_priority

LABELS_DEFAULT = ["Hardware", "Software/Kliniksystem", "Access/Identity", "Netzwerk"]


class Backend(Protocol):
    labels: list[str]

    def logits(self, prepared: list[str]) -> np.ndarray: ...


class OnnxBackend:
    """int8 ONNX model on CPU. One InferenceSession is safe to call from several threads."""

    def __init__(self, model_dir: str | Path, max_len: int = 128, threads: int = 2):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(model_dir / "model.onnx"), opts,
                                         providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(max_len)
        pad = json.loads((model_dir / "tokenizer_config.json").read_text()).get("pad_token", "[PAD]")
        self.tok.enable_padding(pad_id=self.tok.token_to_id(pad) or 0, pad_token=pad)
        cfg = json.loads((model_dir / "config.json").read_text())
        self.labels = [cfg["id2label"][str(i)] for i in range(len(cfg["id2label"]))]

    def logits(self, prepared: list[str]) -> np.ndarray:
        enc = self.tok.encode_batch(prepared)
        feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
        return self.sess.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]


def softmax(x: np.ndarray) -> np.ndarray:
    z = np.exp(x - x.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


@dataclass
class Policy:
    min_confidence: float = 0.60      # top-1 probability needed for "auto"
    min_margin: float = 0.20          # top-1 minus top-2 needed for "auto"
    temperature: float = 1.0          # calibration (scripts/choose_thresholds.py)


@dataclass
class Prediction:
    decision: str                                  # auto | review | invalid
    category: str | None                           # None unless decision == auto
    suggestion: str | None                         # top-1 category, also for review
    confidence: float
    margin: float
    probabilities: dict[str, float]
    priority: str
    priority_rule: str
    priority_signals: list[str] = field(default_factory=list)
    prepared_text: str = ""

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class TicketClassifier:
    def __init__(self, backend: Backend, policy: Policy | None = None):
        self.backend = backend
        self.policy = policy or Policy()

    @property
    def labels(self) -> list[str]:
        return self.backend.labels

    def predict_proba(self, texts: list[str]) -> tuple[list[str], np.ndarray]:
        prepared = [prepare_text(t) for t in texts]
        probs = np.zeros((len(texts), len(self.labels)))
        idx = [i for i, p in enumerate(prepared) if p]
        if idx:
            logits = self.backend.logits([prepared[i] for i in idx])
            probs[idx] = softmax(np.asarray(logits, dtype=float) / self.policy.temperature)
        return prepared, probs

    def decide(self, prepared: str, p: np.ndarray) -> Prediction:
        pr = explain_priority(prepared)
        if not prepared:
            return Prediction("invalid", None, None, 0.0, 0.0, {}, "Low", "invalid_input", [], "")
        order = np.argsort(-p)
        top, second = float(p[order[0]]), float(p[order[1]]) if len(p) > 1 else 0.0
        best = self.labels[order[0]]
        ok = top >= self.policy.min_confidence and (top - second) >= self.policy.min_margin
        return Prediction(
            decision="auto" if ok else "review",
            category=best if ok else None,
            suggestion=best,
            confidence=round(top, 4), margin=round(top - second, 4),
            probabilities={l: round(float(v), 4) for l, v in zip(self.labels, p)},
            priority=pr.priority, priority_rule=pr.rule, priority_signals=pr.signals,
            prepared_text=prepared,
        )

    def classify_batch(self, texts: list[str]) -> list[Prediction]:
        prepared, probs = self.predict_proba(texts)
        return [self.decide(t, p) for t, p in zip(prepared, probs)]

    def classify(self, text: str) -> Prediction:
        return self.classify_batch([text])[0]
