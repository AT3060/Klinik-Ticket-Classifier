## Category model (test split: 120 tickets, never used for training or thresholds)

| Model | 5-fold grouped CV macro-F1 | Test macro-F1 [95 % CI] | Test accuracy | Auto-routed on test | Accuracy on auto-routed | Out-of-scope sent to review | Ambiguous: acceptable or review |
|---|---|---|---|---|---|---|---|
| tfidf_word + LogReg | 0.819 ± 0.025 | 0.798 [0.719, 0.868] | 0.800 | 12% | 1.0 | 95% | 100% |
| tfidf_word_char + LogReg | 0.871 ± 0.013 | 0.925 [0.873, 0.967] | 0.925 | 61% | 1.0 | 88% | 100% |
| geberta (ce) | – | 0.975 [0.941, 1.000] | 0.975 | 83% | 1.0 | 78% | 100% |
| geberta (focal) | – | 0.967 [0.931, 0.993] | 0.967 | 84% | 0.99 | 88% | 100% |
| geberta (weighted_ce) | 0.971 ± 0.018 | 0.967 [0.929, 0.993] | 0.967 | 90% | 0.991 | 72% | 97% |

## Quantization – geberta

| Variant | Size (MB) | Test macro-F1 | Latency (ms, 1 ticket, 2 CPU threads) |
|---|---|---|---|
| pytorch_fp32 | 531.1 | 0.975 | 221.28 |
| onnx_fp32 | 531.9 | 0.975 | 58.41 |
| onnx_int8 | 137.4 | 0.975 | 45.67 |

## Priority rules (gold labels per labelling guidelines)

| Rules | Split | Macro-F1 [95 % CI] | Exact | Within one level | Under-triage | Over-triage | Critical recall |
|---|---|---|---|---|---|---|---|
| v1 | test (n=120) | 0.406 [0.302, 0.487] | 0.40 | 0.87 | 0.52 | 0.08 | 0.57 |
| v1 | trainval (n=480) | 0.338 [0.291, 0.385] | 0.36 | 0.81 | 0.54 | 0.10 | 0.27 |
| v2 | test (n=120) | 0.627 [0.537, 0.714] | 0.61 | 0.94 | 0.23 | 0.17 | 0.71 |
| v2 | trainval (n=480) | 0.694 [0.650, 0.736] | 0.69 | 0.95 | 0.14 | 0.18 | 0.89 |
