# Model versioning, release and rollback

## What a version is

A version is the combination that was evaluated together: **model files + decision thresholds + the metrics they
were released with**. It is registered in `models/registry.json`:

```json
{
  "active": "2.0.0",
  "versions": {
    "1.0.0": {"source": "hf://Areftawana3/klinik-ticket-classifier-geberta-int8", "path": "models/1.0.0",
              "sha256": "…", "policy": {"min_confidence": 0.5, "min_margin": 0.0, "temperature": 1.0}, "notes": "…"},
    "2.0.0": {"source": "hf://Areftawana3/klinik-ticket-classifier-v2-int8@<commit>", "path": "models/2.0.0",
              "sha256": "…", "policy": {"min_confidence": …, "min_margin": …, "temperature": …},
              "metrics": {"test_macro_f1_int8": …, "latency_ms_int8": …}, "created": "…", "notes": "…"}
  }
}
```

Version numbers: **major** = new training data or labels (results not comparable), **minor** = retraining or new
thresholds on the same data, **patch** = re-export without changing weights. The priority rules have their own
version (`ktc.priority.RULES_VERSION`), which is part of the API release.

## Release checklist

1. `python scripts/prepare_data.py` and `python -m pytest -q` pass.
2. Train on Kaggle (`notebooks/train_on_kaggle.ipynb`): stage 1, stage 2, optional CV.
3. `scripts/quantize.py --version X.Y.Z` exports, benchmarks and **registers** the version (inactive), with
   checksum, thresholds and test metrics, and copies the files to `models/X.Y.Z/`.
4. Upload the deploy folder to the Hub; put `hf://<repo>@<commit>` into the version's `source`. The commit pins
   the exact files.
5. Compare with the active version in `results/results.md`. Release only if test macro-F1 is not worse beyond its
   confidence interval, the out-of-scope review rate is not lower, and no new under-triage appears.
6. Set `"active"` to the new version, commit the registry, deploy.

## Deployment

```bash
python scripts/fetch_model.py --version 2.0.0        # downloads, verifies or pins the sha256
docker build -t ktc:2.0.0 .                          # CPU image, no PyTorch
docker run -e KTC_API_KEYS=… -p 8000:8000 ktc:2.0.0
```

At start-up the service loads the active version, verifies the checksum, and only then reports `/ready`.

## Rollback

Either set `"active"` back to the previous version and redeploy, or start the same image with
`KTC_MODEL_VERSION=1.0.0`. Model files, thresholds and metrics of every version stay in the registry, so a
rollback restores the model **and** its thresholds together. Nothing is overwritten: registering an existing
version number is refused.

## Current state

- `2.0.0` (**active**): two-stage GeBERTa-base, CE loss, trained on the v2 data (600 tickets, grouped split),
  int8 ONNX, pinned to commit `7c9f5b9` of `Areftawana3/klinik-ticket-classifier-v2-int8`. Threshold 0.9805
  after temperature 1.45, chosen on validation with a 10 % review budget. Test macro-F1 0.975, 83 % auto-routed
  with 0 errors, 31 of 40 out-of-scope tickets sent to review.
- `1.0.0`: the v1 model, trained on the v1 data. Private, not distributed; listed only to show rollback. Its
  thresholds were not chosen on a validation split.
