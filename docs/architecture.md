# Architecture

## Training and evaluation pipeline

```mermaid
flowchart TB
  subgraph data["Data (scripts/prepare_data.py)"]
    D1[tickets.jsonl<br/>600 tickets, gold category + priority] --> G[group paraphrases<br/>explicit groups ∪ char-4-gram cosine ≥ 0.55]
    G --> S[stratified GROUP split]
    S --> TR[train 384]
    S --> VA[validation 96]
    S --> TE[test 120]
    TR & VA --> CV[5 grouped CV folds]
    S --> CHK[checks: no group or near-duplicate<br/>across splits]
    TF[Tobi-Bueck German tickets<br/>tags → 4 categories] --> T1[transfer train/val]
  end
  subgraph train["Training (scripts/train.py, GPU)"]
    T1 --> ST1[stage 1: GeBERTa-base<br/>general IT-ticket language]
    TR --> AUG[augment ×15<br/>train split only]
    AUG --> ST2[stage 2: hospital domain<br/>CE (deployed) / weighted CE / focal]
    ST1 --> ST2
    VA --> ES[early stopping]
    ES --> ST2
    ST2 --> CAL[temperature scaling<br/>+ review thresholds<br/>on validation]
  end
  subgraph eval["Evaluation (once)"]
    CAL --> EV[test: macro-F1 + 95 % CI, per class,<br/>confusion matrix, per style, coverage, ECE]
    CAL --> REL[out-of-scope + ambiguous sets]
    PRI[priority rules v1/v2] --> PEV[vs gold priority:<br/>under/over-triage, Critical recall]
  end
  CAL --> Q[int8 ONNX export + benchmark<br/>scripts/quantize.py]
  Q --> REG[models/registry.json<br/>version, sha256, thresholds, metrics]
```

## Serving

```mermaid
flowchart LR
  C[Ticket system / service desk] -- "POST /v1/classify<br/>X-API-Key" --> V[validation<br/>length, type, NUL, ticket_id]
  V --> L[concurrency limit<br/>503 when full]
  L --> P[prepare_text<br/>PII masked]
  P --> M[ONNX int8, CPU]
  M --> T[temperature]
  T --> DEC{confidence ≥ c<br/>margin ≥ m}
  DEC -- yes --> AUTO[decision: auto]
  DEC -- no --> REV[decision: review<br/>+ suggestion]
  P --> PR[priority rules<br/>+ deciding rule]
  AUTO & REV & PR --> OUT[response + request_id]
  OUT -. "POST /v1/feedback" .-> FB[(feedback.jsonl<br/>masked text, model version)]
  OUT --> LOG[JSON logs:<br/>hash + length, never text]
  OUT --> MET[/metrics: review rate,<br/>confidence, failures, feedback agreement/]
  REGI[(registry.json<br/>sha256 verified at start)] --> M
```

## Components

| Module | Responsibility | Tested in |
|---|---|---|
| `ktc/clinical_text.py` | normalisation, GDPR masking, abbreviation annotation, augmentation | `tests/test_preprocessing.py` |
| `ktc/priority.py` | priority rules v2, each result names the deciding rule | `tests/test_priority.py`, `scripts/evaluate_priority.py` |
| `ktc/predictor.py` | ONNX backend, temperature, auto/review policy | `tests/test_policy.py` |
| `ktc/data.py` | grouping, grouped split, leakage report, train-only augmentation | `tests/test_data_and_eval.py` |
| `ktc/metrics.py`, `ktc/evaluation.py` | bootstrap CIs, per-class metrics, coverage, ECE, threshold choice | `tests/test_data_and_eval.py` |
| `ktc/registry.py` | model versions, checksums, rollback | `tests/test_data_and_eval.py` |
| `ktc/api.py` | REST API, auth, logging, metrics, feedback, overload/timeout handling | `tests/test_api.py` |

## Why a decision policy and not only a label

A classifier always outputs one of its four labels, also for "Die Heizung ist kalt". The service therefore
returns `decision = auto | review | invalid`. Only `auto` tickets are routed without a human; the thresholds
(top-1 probability and margin to top-2, after temperature scaling) are chosen on the validation split so that
at least 97 % of auto-routed validation tickets are correct **and** at least 10 % of validation tickets (the
least confident) go to review (review budget). Their real effect is then measured on the test, out-of-scope and
ambiguous sets. Without the budget, a well-fitted model meets the accuracy target on every validation ticket and
nothing is ever held back; in the first GPU run that let all 40 out-of-scope tickets through.

## Why priority is rule-based

Priority mixes the problem (what is broken) with context (where, how many people, whether patient care stops)
and must be explainable when it is wrong. Rules give a reason for each decision and can be corrected one rule
at a time; the price is lower accuracy than a model might reach, which is measured, not assumed
(`results/priority/`). A learned priority model is a candidate once real, labelled tickets exist.
