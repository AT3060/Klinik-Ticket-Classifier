"""Export the fine-tuned model to ONNX, quantize it to int8, MEASURE the trade-off and
register the result as a new model version.

    python scripts/quantize.py --model runs/geberta/stage2/model --out runs/geberta/onnx \
        --version 2.0.0 --notes "v2 data, grouped split"

Dynamic int8 quantization stores the Linear-layer weights as 8-bit integers (about 4x smaller)
and quantizes activations on the fly; no calibration data needed, runs on any CPU.
The deployable folder (model.onnx + tokenizer + config + policy.json) is written to
<out>/deploy and registered in models/registry.json with its sha256 and test metrics.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ktc.clinical_text import prepare_text  # noqa: E402
from ktc.registry import sha256_of  # noqa: E402
from scripts.prepare_data import LABELS, read_jsonl  # noqa: E402

TEST = Path("data/processed/hospital_test.jsonl")


def export_onnx(model_dir: str, out: Path) -> Path:
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    model.config.return_dict = False
    enc = tok(["Das PACS ist nicht erreichbar."], return_tensors="pt")
    names = [n for n in ("input_ids", "attention_mask", "token_type_ids") if n in enc]
    path = out / "model_fp32.onnx"
    torch.onnx.export(model, tuple(enc[n] for n in names), str(path), input_names=names, output_names=["logits"],
                      dynamic_axes={**{n: {0: "batch", 1: "seq"} for n in names}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    tok.save_pretrained(out)
    model.config.save_pretrained(out)
    return path


class OnnxProba:
    def __init__(self, onnx_path: Path, tokenizer_dir: Path, max_len: int = 128):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir)
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.max_len = max_len

    def __call__(self, texts: list[str]) -> np.ndarray:
        enc = self.tok(texts, truncation=True, max_length=self.max_len, padding=True, return_tensors="np")
        logits = self.sess.run(None, {k: v.astype(np.int64) for k, v in enc.items() if k in self.inputs})[0]
        e = np.exp(logits - logits.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)


def torch_proba(model, tok, texts, max_len=128):
    with torch.no_grad():
        enc = tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        return torch.softmax(model(**enc).logits, -1).numpy()


def benchmark(predict, n_latency: int = 50) -> dict:
    rows = read_jsonl(TEST)
    texts = [prepare_text(r["text"]) or "leer" for r in rows]
    pred = [LABELS[i] for i in predict(texts).argmax(-1)]
    one = [prepare_text("Kein WLAN auf der ITS, Monitore verlieren die Verbindung.")]
    predict(one)
    t = time.perf_counter()
    for _ in range(n_latency):
        predict(one)
    return {"test_macro_f1": round(f1_score([r["label"] for r in rows], pred, average="macro"), 4),
            "latency_ms_single_ticket": round((time.perf_counter() - t) / n_latency * 1000, 2)}


def register(registry: Path, version: str, deploy: Path, policy: dict, metrics: dict, notes: str,
             source: str = "") -> None:
    reg = json.loads(registry.read_text()) if registry.exists() else {"active": None, "versions": {}}
    if version in reg["versions"]:
        raise SystemExit(f"version {version} already registered; pick a new version number")
    target = registry.parent / version                      # models/<version>: what the service loads
    shutil.copytree(deploy, target, dirs_exist_ok=True)
    reg["versions"][version] = {"source": source, "path": f"models/{version}",
                                "sha256": sha256_of(target / "model.onnx"),
                                "policy": policy, "metrics": metrics, "created": date.today().isoformat(),
                                "notes": notes}
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(json.dumps(reg, indent=2))
    print(f"registered {version} in {registry} (active is still {reg['active']!r}; activate it after review)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", required=True, help="semantic version of this release, e.g. 2.0.0")
    ap.add_argument("--registry", default="models/registry.json")
    ap.add_argument("--notes", default="")
    ap.add_argument("--source", default="", help="where the files will be published, e.g. hf://user/repo@<commit>")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    fp32 = export_onnx(args.model, out)
    int8 = out / "model_int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    tok = AutoTokenizer.from_pretrained(args.model)
    pt = AutoModelForSequenceClassification.from_pretrained(args.model).eval()
    mb = lambda p: round(Path(p).stat().st_size / 2**20, 1)  # noqa: E731
    pt_size = sum(f.stat().st_size for f in Path(args.model).glob("*.safetensors")) / 2**20
    report = {"pytorch_fp32": {"size_mb": round(pt_size, 1), **benchmark(lambda t: torch_proba(pt, tok, t))},
              "onnx_fp32": {"size_mb": mb(fp32), **benchmark(OnnxProba(fp32, out))},
              "onnx_int8": {"size_mb": mb(int8), **benchmark(OnnxProba(int8, out))}}
    (out / "quantization_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    deploy = out / "deploy"
    deploy.mkdir(exist_ok=True)
    shutil.copy(int8, deploy / "model.onnx")
    AutoTokenizer.from_pretrained(out).save_pretrained(deploy)
    shutil.copy(out / "config.json", deploy / "config.json")
    policy_file = Path(args.model) / "policy.json"
    policy = json.loads(policy_file.read_text()) if policy_file.exists() else {}
    if policy_file.exists():
        shutil.copy(policy_file, deploy / "policy.json")
    register(Path(args.registry), args.version, deploy, policy,
             {"test_macro_f1_int8": report["onnx_int8"]["test_macro_f1"],
              "latency_ms_int8": report["onnx_int8"]["latency_ms_single_ticket"]}, args.notes, args.source)


if __name__ == "__main__":
    main()
