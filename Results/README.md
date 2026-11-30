# Results

The verifier's per-claim output, the per-question scores, the routers' decisions and the
frontier models' answers on the 135 evaluation questions of the question bank
(`../Question-bank`).

| Path | Content |
|---|---|
| `verifier-labels/pipelines/<pipeline>.jsonl` | the three pipelines' answers, claim by claim |
| `verifier-labels/frontier-paper/<model>.jsonl` | the frontier models' answers reported in the paper, claim by claim |
| `verifier-labels/frontier-rerun/<model>.jsonl` | the frontier models' rerun answers (CPIC-links prompt), claim by claim |
| `verifier-labels/gt-v2-rescoring/<answer set>_<system>.jsonl` | the 10 questions whose GT claims were corrected, scored again with both GT versions |
| `scores/per_question.csv` | P, R and F1.5 of every record above |
| `scores/per_question_by_system.csv` | each pipeline's, router's and frontier model's score on each question, with the original and with the corrected GT claims |
| `routing/decisions.csv` | the pipeline each of the nine routers picked for each question, and the question's fold |
| `frontier-answers/paper/<model>.jsonl` | the frontier models' answers reported in the paper |
| `frontier-answers/rerun/<model>.jsonl` | the frontier models' rerun answers |

## What was scored

**Pipelines.** `api_only`, `reasoning_only` and `full` (the names used in `../PGxRoute`). The
pipelines were run end to end repeatedly. The runs' results differ little (a pipeline's mean F1.5
on a tier varies by 1.2 to 4.1 points between runs), so this folder holds one run as an example
(`run` = `r1`). Reasoning-only answered all 135 questions. API-only and Full answered the 90 hard
and intermediate questions; they have no record for the 45 common questions, where their score is
counted as 0. The pipelines' answers appear as their decomposed claims.

**Frontier models, paper runs.** GPT-5.4, GPT-5.6-sol, Gemini-3.8-flash and
Gemini-3.1-pro-preview, asked with `../Frontier-baselines/prompts/system_prompt_paper.txt`. Each
model has one answer per question (`run` = `main`; Gemini-3.8-flash has none for question 0) and
repeated answers to some questions (`repeat1`, `repeat2`, ...):

| Model | Questions with repeats | Repeated answers |
|---|---|---|
| `gpt-5.4` | 6 | 12 |
| `gpt-5.6-sol` | 13 | 19 |
| `gemini-3.8-flash` | 6 | 15 |
| `gemini-3.1-pro-preview` | 6 | 15 |

A model's score on a question is the mean over its answers to that question.

**Frontier models, reruns.** The same models and settings on the 90 hard and intermediate
questions, asked with `../Frontier-baselines/prompts/system_prompt_rerun.txt`, which lists the
CPIC guideline pages and the CPIC API address; the GPT models were limited to 10 web-search
calls per question. Scored on 2026-11-27. Seven answers are missing:

| Model | Missing questions | Reason |
|---|---|---|
| `gpt-5.4` | 7, 68, 163 | the request ran past the runner's 30-minute timeout and was not resent |
| `gemini-3.8-flash` | 66 | no usable reply after three resends |
| `gemini-3.1-pro-preview` | 66, 79, 84 | no usable reply after three resends |

**GT version 2 rescoring.** The GT claims of 10 questions (1, 5, 6, 12, 25, 45, 55, 64, 66, 68)
were corrected after an audit (`../Question-bank/gt_v2_changes.jsonl`). For these questions, the
pipeline answers, each frontier model's `main` answer of the paper runs and its rerun answer were
scored again on 2026-11-28 through the whole verifier, once against the corrected claims
(`gt_version` = `v2`) and once against the original claims as a control (`v1`): 107 answers, 214
records. An answer is decomposed and labelled anew in each scoring, so a control record is not
identical to the earlier record of the same answer.

## Verifier labels

One JSON record per scored answer:

| Field | Content |
|---|---|
| `answer_set` | `paper` or `rerun` |
| `system` | the pipeline or the model |
| `run` | `r1` for a pipeline; `main` or `repeat<k>` for a frontier model |
| `question_id`, `tier` | as in the question bank |
| `gt_version` | `v1`: the original GT claims, which the scores reported in the paper use; `v2`: the corrected claims |
| `label_judge` | the labelling judge |
| `scored` | `paper` for the scoring behind the reported results, otherwise the date of a later scoring |
| `n_answer_claims`, `n_gt_claims`, `n_extra` | the claim counts that enter the score |
| `P`, `R`, `F1.5` | the scores of this answer |
| `answer_claims` | one entry per answer claim: `claim`, `label` (`addressed`, `partially_addressed`, `extra` or `wrong`), `matching_gt` (indices into `gt_claims`, where the judge named any) and `credit` (the grading judge's credit, for `addressed` and `partially_addressed` claims) |
| `gt_claims` | one entry per GT claim: `claim`, `label` (`covered`, `partial` or `missing`) and `credit` (for `covered` and `partial` claims) |

`label` is the label after the labelling judge's consistency pass; where that pass changed a
label, `label_before_correction` gives the first one.

The scores follow `../Verifier`:

- P = sum of the answer claims' credits / (`n_answer_claims` − 0.9 · `n_extra`);
- R = sum of the GT claims' credits / `n_gt_claims`;
- F1.5 = 3.25 · P · R / (2.25 · P + R).

`n_extra` counts the `extra` labels before the consistency pass. An answer with no claims scores 0.

## Scores

`scores/per_question.csv` holds one row per record: the fields above without the claim lists.

A router's score on a question is the score of the pipeline it picked (`routing/decisions.csv`),
and 0 where it sent a common question to API-only or Full.

`scores/per_question_by_system.csv` holds one row per system and question, so that a result is
the mean of a column over the questions of interest:

| Column | Content |
|---|---|
| `answer_set` | `paper` or `rerun` |
| `kind`, `system` | `pipeline`, `router` (the nine routers of `routing/decisions.csv`) or `frontier`, and its name |
| `question_id`, `tier` | as in the question bank |
| `n_answers` | the number of scored answers behind the row; 0 where API-only or Full gave no answer to a common question (score 0) |
| `P_gt_v1`, `R_gt_v1`, `F1.5_gt_v1` | the score with the original GT claims: the mean over the system's answers to the question |
| `P_gt_v2`, `R_gt_v2`, `F1.5_gt_v2` | the score with the corrected GT claims |

For the 10 questions whose claims were corrected, the corrected score is the original score plus
the difference between the two scorings of 2026-11-28 (`v2` minus the `v1` control), so that it
changes only by what the correction changes and not by the variation between two scorings of the
same answer. For every other question the two scores are the same. A frontier model has no row for
a question it gave no answer to.

## Routing decisions

`routing/decisions.csv` holds one row per evaluation question:

| Column | Content |
|---|---|
| `question_id`, `tier` | as in the question bank |
| `classifier_fold` | the question's fold (0 or 1) in the text classifiers' two-fold cross-validation, as in `../Question-bank/folds.txt`; its pick comes from the classifier trained on the other fold |
| `llm_router_fold` | the question's fold (A or B) in the trained LLM routers' two-fold cross-validation; its pick comes from the router trained on the other fold |
| `fg_untrained`, `fg_optimal`, `fg_token_efficient` | the pick of the facet-guided (FG) LLM router: untrained, and trained with cost weight 0.4 and 0.8 |
| `sf_untrained`, `sf_optimal`, `sf_token_efficient` | the pick of the self-faceted (SF) LLM router: untrained, and trained with cost weight 0.2 and 0.8 |
| `logistic_regression`, `xgboost` | the picks of the two text classifiers |
| `rule_baseline` | the pick of the rule baseline |

The untrained routers and the rule baseline are not trained, so no fold applies to them.

## Frontier answers

One JSON record per answer: `answer_set`, `system`, `run`, `question_id`, `tier`, `answer` (the
answer text), `n_search_calls`, `search_queries` and `finish_reason` (Gemini models), `tokens` and
`usage` (the API's usage record). `tokens` is input plus output tokens for a GPT model, and
prompt, candidate and thought tokens for a Gemini model.

## Licence

The files in this folder are under the Creative Commons Attribution 4.0 International licence
(CC BY 4.0, `LICENSE`). The frontier models' answers may quote text from the web pages they
searched, which remains under its owners' terms.
