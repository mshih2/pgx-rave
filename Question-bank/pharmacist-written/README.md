# Pharmacist-written questions

The 12 hard questions with question IDs 0–11 of the PGx question bank. Ten are in the evaluation
set and two (3 and 11) in the tuning set.

Three licensed pharmacists experienced in interpreting CPIC guidelines took part as research
collaborators. They defined with us the principles for a question-answer pair (the elements a
question must state, the facets an answer must cover and the answer format) and wrote 12 hard
sample pairs themselves, questions and answers, from the CPIC guidelines and drug information.
They were informed of the planned data release and consented.

- **Ten pairs are in the bank** with the pharmacists' question unchanged (IDs 1–3 and 5–11;
  `validation_status` `pharmacist-written`). The GT of each (`ground_truth`) is the pharmacists'
  answer, extended against the CPIC guideline and supplement text in LLM-assisted review rounds.
- **Two pairs were replaced** because they fall outside the CPIC sources the bank is built on:
  the warfarin pair (CPIC's warfarin guidance is a dosing algorithm) and the irinotecan pair
  (CPIC has no irinotecan guideline). Questions 0 and 4 are their replacements. They were
  generated with AI assistance, like the questions in `../ai-assisted`, and reviewed by a
  pharmacist (`pharmacist-reviewed`).
- `sample_pairs.jsonl` holds the 12 pairs as the pharmacists wrote them.

For scoring, each GT was decomposed into claims and the claims curated like those of the other
questions (`../../Question-generation`).

The pharmacists' pairs are also the model for the AI-assisted questions in `../ai-assisted`,
which were generated to match them in what an answer must cover, its format and its
easy-to-digest style.

## Format

`questions.jsonl` holds the 12 questions as used in the evaluation and tuning, one per line, in
the format of `../ai-assisted/questions.jsonl`:

| Field | Content |
|---|---|
| `question_id` | 0 to 11 (the questions in `../ai-assisted` are numbered from 12) |
| `tier` | `hard` |
| `split` | `evaluation` or `tuning` |
| `validation_status` | `pharmacist-written` (1–3, 5–11) or `pharmacist-reviewed` (0, 4); the four values are defined in `../ai-assisted/README.md` |
| `question` | the question text |
| `ground_truth` | the GT answer |
| `gt_claims` | the curated GT claims, version 2 |
| `gt_claims_v1` | the original GT claims; present only for the questions whose claims changed (1, 5, 6) |

An LLM-assisted audit of the GT claims (2026-11-28) covered questions 0, 1, 4, 5 and 6 of this
folder and changed claims of questions 1, 5 and 6. `gt_claims` holds the corrected claims and
`gt_claims_v1` the original ones, which the scores reported in the paper use;
`../gt_v2_changes.jsonl` lists each change with its basis in the CPIC source. `ground_truth` was
not edited; where it differs from `gt_claims`, the claims are the corrected text.

`sample_pairs.jsonl` holds one pair per line:

| Field | Content |
|---|---|
| `pair` | 1 to 12 |
| `question_id` | the pair's question ID in the bank; `null` for the two replaced pairs (1 and 5) |
| `question` | the pharmacists' question |
| `answer` | the pharmacists' answer |

Each answer follows the same format: step-by-step reasoning, the key data points and their
sources, and a final answer. `sample_pairs.jsonl` can be passed directly to
`python run.py import-examples` in `../../Question-generation`, which uses the pairs as the
example pairs for generating questions.

## Use

The questions describe invented patients; no patient data were used. The pairs are for research,
not clinical decisions.

## Licence

The question-answer pairs are under the Creative Commons Attribution 4.0 International licence
(CC BY 4.0, `LICENSE`). Text quoted from other sources remains under its owners' terms.
