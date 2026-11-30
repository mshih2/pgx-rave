# AI-assisted questions

This folder holds 153 questions of the PGx question bank that were generated with AI assistance
and then curated: every question except question IDs 0–11 (in `../pharmacist-written`), which are
the ten questions written by pharmacists and the two that replaced the pharmacists' other pairs.
Each question comes with its long-form ground-truth (GT) answer and the GT claims the Verifier
scores answers against.

## The question bank

The bank has 165 English questions, 55 per tier. Tiers are defined by where the evidence lives.
Thirty questions (10 per tier) were used to tune the pipeline prompts and test basic routing
methods. The remaining 135 (45 per tier) are the evaluation set; after decomposition, they hold
2,040 GT claims (2,026 after the corrections of GT version 2, below).

| Tier | Evidence an answer needs | Questions | Evaluation | Tuning |
|---|---|---|---|---|
| hard | CPIC guideline or supplement text beyond the CPIC API's core recommendation | 55 | 45 | 10 |
| intermediate | one CPIC API lookup | 55 | 45 | 10 |
| common | none from CPIC: everyday medication questions with no PGx content | 55 | 45 | 10 |

This folder holds all of them except the 12 hard questions with IDs 0–11 (10 evaluation, 2
tuning):

| Tier | Questions here | Evaluation | Tuning |
|---|---|---|---|
| hard | 43 | 35 | 8 |
| intermediate | 55 | 45 | 10 |
| common | 55 | 45 | 10 |
| total | 153 | 125 | 28 |

## How they were made

We built the bank with three licensed pharmacists experienced in interpreting CPIC guidelines.
They defined with us the principles for a question-answer pair (the elements a question must
state, the facets an answer must cover and the answer format) and wrote 12 hard sample pairs from
the CPIC guidelines and drug information.

- **Hard and intermediate questions** were generated with AI assistance, modelled on these 12 in
  what an answer must cover, its format and its easy-to-digest style. Their GT is built only from
  the tier's CPIC source and verified against it; where CPIC is silent, the GT says so. Hard GT
  was written by Claude Fable 5.1 from minimal guideline and supplement passages selected by two
  LLMs (Claude Opus 4.8 and Fable 5.1). Intermediate GT is curated with AI from related CPIC API
  lookups and trimmed to the information relevant to the question.
- **Common questions** were also generated with AI assistance; their GT was reached through a
  discussion between Opus 4.8 and Fable 5.1.

LLMs cross-reviewed each new question, and the non-pharmacist authors then checked every item word
by word. Each GT was decomposed into single-fact claims, and the claims were curated against the GT
and its sources. `../../Question-generation` is the code for this process.

## Validation

A pharmacist has reviewed the question and GT of two hard questions in this folder (50 and 68);
the review of the other AI-assisted hard questions is in progress. No other question or GT in
this folder has yet been reviewed by a pharmacist.

An LLM-assisted audit (2026-11-28) checked the GT claims of the 30 questions whose answer involves
more than one gene, one claim at a time, against the CPIC guideline, supplement and API text: 754
claims in all, 584 of them in the 25 audited questions of this folder.

Each question's `validation_status` gives the first of these that applies:

| `validation_status` | Meaning | Questions in the bank | In this folder |
|---|---|---|---|
| `pharmacist-written` | the question was written by pharmacists; the GT is their answer rewritten against the CPIC sources with LLM assistance | 10 | 0 |
| `pharmacist-reviewed` | generated with AI assistance; the question and GT were reviewed by a pharmacist | 4 | 2 |
| `LLM-audited` | generated with AI assistance; the GT claims were checked against the CPIC sources in the audit | 24 | 24 |
| `unverified` | generated with AI assistance and checked as described above, with no pharmacist review and no claim-level audit | 127 | 127 |

The audit also covered six questions listed under the first two statuses (0, 1, 4, 5, 6 and 68).

## GT versions

The audit led to 34 changes in the GT claims of 10 questions (1, 5, 6, 12, 25, 45, 55, 64, 66 and
68; seven of them in this folder): 18 claims rewritten, 15 deleted and 1 added.
`../gt_v2_changes.jsonl` lists each change with the claim before and after and the basis in the
CPIC source.

- `gt_claims` holds the corrected claims (version 2): 2,026 claims in the evaluation set.
- For the 10 changed questions, `gt_claims_v1` keeps the original claims (version 1): 2,040 claims
  in the evaluation set. The scores reported in the paper use version 1; `../../Results` holds
  the scores of these 10 questions against both versions.
- `ground_truth`, the long-form answer, was not edited. Where it differs from `gt_claims`, the
  claims are the corrected text.

## Format

`questions.jsonl` holds one question per line:

| Field | Content |
|---|---|
| `question_id` | the question's number in the full bank (12 to 164) |
| `tier` | `hard`, `intermediate` or `common` |
| `split` | `evaluation` or `tuning` |
| `validation_status` | `pharmacist-reviewed`, `LLM-audited` or `unverified` (see Validation) |
| `question` | the question text |
| `ground_truth` | the GT answer |
| `gt_claims` | the curated GT claims, version 2 |
| `gt_claims_v1` | the original GT claims; present only for the questions whose claims changed (12, 25, 45, 55, 64, 66, 68) |

The text classifiers' two-fold cross-validation split of the 135 evaluation questions is in
`../folds.txt` (one question ID and its fold, 0 or 1, per line); the trained LLM routers' split
is the `llm_router_fold` column of `../../Results/routing/decisions.csv`.

To score an answer, pass `question` and `gt_claims` to the Verifier (`../../Verifier`).
`../../Router-training/scripts/build_data.py --folds ../folds.txt` reads this file as a bank and
writes the training rows of each fold to their own file; tuning questions, which have no fold, go
to `all.jsonl`.

## Use

The questions describe invented patients; no patient data were used. The pairs are for research,
not clinical decisions.

## Licence

The question-answer pairs are under the Creative Commons Attribution 4.0 International licence
(CC BY 4.0, `LICENSE`). Text quoted from the CPIC API is CC0 1.0. Passages quoted from CPIC
guideline articles and supplements remain under their publishers' terms.
