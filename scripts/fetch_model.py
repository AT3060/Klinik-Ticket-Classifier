"""Download a registered model version from the Hugging Face Hub and pin its checksum.

    python scripts/fetch_model.py --version 1.0.0

Reads models/registry.json, downloads the entry's "source" (repo id + revision) into its
"path", computes the sha256 of model.onnx and
  * writes it into the registry if the entry has none yet (first download), or
  * refuses if it differs from the pinned value (the Hub file changed: never deploy that silently).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ktc.registry import sha256_of  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--registry", default="models/registry.json")
    args = ap.parse_args()
    from huggingface_hub import snapshot_download

    reg_path = Path(args.registry)
    reg = json.loads(reg_path.read_text())
    e = reg["versions"][args.version]
    repo, _, rev = e["source"].removeprefix("hf://").partition("@")
    path = Path(e["path"])
    if not path.is_absolute():
        path = reg_path.parent.parent / path
    snapshot_download(repo, revision=rev or None, local_dir=path)
    digest = sha256_of(path / "model.onnx")
    if e.get("sha256") and e["sha256"] != digest:
        raise SystemExit(f"checksum mismatch for {args.version}: registry {e['sha256'][:12]}, downloaded {digest[:12]}")
    if not e.get("sha256"):
        e["sha256"] = digest
        reg_path.write_text(json.dumps(reg, indent=2))
        print(f"pinned sha256 {digest[:12]}… for {args.version}")
    print(f"model {args.version} ready in {path}")


if __name__ == "__main__":
    main()
