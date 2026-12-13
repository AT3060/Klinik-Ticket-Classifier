# Datasheet: hospital IT tickets (v2)

## Composition

| File | Rows | Fields |
|---|---|---|
| `data/hospital/tickets.jsonl` | 600 | `id`, `text`, `label` (4 categories, 150 each), `priority` (Low 151, Medium 235, High 138, Critical 76), `group` (incident), `style`, `source` |
| `data/hospital/out_of_scope.jsonl` | 40 | non-IT requests; expected decision `review` |
| `data/hospital/ambiguous.jsonl` | 30 | tickets with two or three defensible categories (`acceptable`) |

Writing styles in `tickets.jsonl`: standard 495, hard (no usual keywords) 45, colloquial 41, abbreviation-heavy 19.

## How it was created

| `source` | Rows | Description |
|---|---|---|
| `author_v1` | 197 | tickets written for v1 of this project by the author, partly drafted with AI assistance and reviewed |
| `reworded` | 28 | v1 example sentences that were not the author's own wording, rewritten with new wording and the same category |
| `author_v2` | 375 | new tickets written for v2, drafted with AI assistance from incident scenarios and reviewed by the author; paraphrases of one scenario share a `group` |

All tickets are **synthetic**. No real ticket, patient, employee or hospital is represented; product names of
clinical systems are replaced by generic terms (KIS, PACS, LIS, RIS, PDMS). Names that appear ("Frau Schmidt",
"dr. weber") are invented and exist to test the masking of personal data.

Priorities were labelled per ticket following [labeling_guidelines.md](labeling_guidelines.md), by reading the
ticket, not by running the code's priority rules.

## Splits

`scripts/prepare_data.py` groups tickets (explicit incident groups joined with near-duplicates, character-4-gram
cosine ≥ 0.55; 512 groups) and makes a stratified **group** split: train 384, validation 96, test 120 (each
balanced by category), plus 5 grouped cross-validation folds over train + validation. It refuses to write the
splits if a group or a near-duplicate crosses a split. The result is in `data/processed/split_report.json`
(highest similarity between a test ticket and any train/validation ticket: 0.53).

## Transfer data (stage 1 only)

[Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets):
synthetic multilingual customer-support tickets, German subset, licensed **CC BY-NC 4.0**. Tags are mapped to the
four categories by keyword; tickets whose two strongest tags disagree are dropped. Consequence: models trained with
stage 1 are for **non-commercial** use.

## Known biases and gaps

- **Single author.** Vocabulary, sentence length and the idea of what a "typical" ticket is come from one person
  (and the AI assistant used for drafting). Real tickets are longer, contain several problems, signatures,
  forwarded threads and much more noise.
- **Balanced by design.** Real queues are not balanced (Access/Identity tickets are usually the most frequent).
  Precision per class will shift with real class frequencies.
- **Priority labels by one annotator**, no agreement study (see the guidelines).
- **Test size.** 120 test tickets give 95 % intervals of roughly ±5 points on macro-F1.

## Intended use

Development and evaluation of the classifier in this repository; demonstration of an evaluation method for small
datasets. Not suitable for estimating how a model will perform on a real hospital's tickets.

## Licence

The tickets in `data/hospital/` are released under the repository's MIT licence. The transfer data keeps its own
CC BY-NC 4.0 licence and is not redistributed here; `prepare_data.py --with_transfer` downloads it.
