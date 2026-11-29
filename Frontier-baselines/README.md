# Frontier-model baselines

The system prompts and runner used to ask frontier models with web search the same questions the
PGxRoute pipelines answer. The comparison asks whether a clinician would do as well with a
general-purpose frontier model and web search, which must find and correctly convey the CPIC
content that PGxRoute reads directly.

## Prompts

| File | Used for |
|---|---|
| `prompts/system_prompt_paper.txt` | the frontier runs reported in the paper |
| `prompts/system_prompt_rerun.txt` | the reruns that point the models to the CPIC sources |

Each file is a whole system prompt, sent unchanged to every model. The user turn is the question
text alone, with nothing added. The answers of both sets of runs and their scores are in
`../Results`.

Grok 4.5 condensed the paper prompt from three pipeline prompts of the time (API-only, an earlier
Full-pipeline reasoner and Reasoning-only), keeping their answer rules and dropping those that
presuppose retrieved text pasted into the prompt; we then edited it twice by hand. The rules kept
are: strength labels, the primary-before-conditional order, the evidence-grade vs. classification
rule, the ban on fabricated citation identifiers, the scope guard, the FINAL ANSWER line, and one
worked example on an invented gene and drug.

The rerun prompt is the paper prompt with three changes:

- a gene-drug answer may use CPIC sources only: the CPIC guideline, its supplement and the CPIC
  API;
- the sentence that lets an answer attribute a recommendation to FDA, DPWG or PharmGKB is removed;
- it lists the page of each of 29 CPIC guidelines and the address of the CPIC API, and tells the
  model it may call the API or reason from its own knowledge.

## Models and settings

| Model | API | Settings |
|---|---|---|
| GPT-5.4 (`gpt-5.4`), GPT-5.6-sol (`gpt-5.6-sol`) | OpenAI Responses API | `instructions` = the prompt, `input` = the question; reasoning effort `high`; tools `[web_search]`, `tool_choice` `auto`; no temperature or output cap set |
| Gemini-3.8-flash (`gemini-3.8-flash`), Gemini-3.1-pro-preview (`gemini-3.1-pro-preview`) | Gemini `generateContent` | `system_instruction` = the prompt, one user turn = the question; tools `[google_search]` (Google Search grounding); temperature 0.0 |

`--max-tool-calls N` caps the number of web-search calls of a GPT model; some GPT calls in the
paper runs and every GPT call in the reruns set it to 10. In the paper runs, each model answered
every question once and a few questions several times (`../Results/README.md` lists them). Claude
and Grok are not among the baselines: we used them heavily in this work, so their answers could be
favoured.

## Running

```bash
export OPENAI_API_KEY=...    # for gpt-*
export GEMINI_API_KEY=...    # for gemini-*
python run.py --model gpt-5.4 --questions questions.jsonl --out answers/gpt-5.4
python run.py --model gemini-3.8-flash --questions questions.jsonl --out answers/gemini-3.8-flash

# the rerun setting
python run.py --model gpt-5.4 --questions questions.jsonl --out answers_rerun/gpt-5.4 \
    --prompt prompts/system_prompt_rerun.txt --max-tool-calls 10
```

`--prompt` picks the system prompt file; the default is `prompts/system_prompt_paper.txt`.

`questions.jsonl` holds one `{"question_id": ..., "question": ...}` per line. Each answer is
written to `<out>/<question_id>.json` with the answer text, the number of search calls and the
vendor's token usage. Existing files are skipped, so a run can be resumed. `run.py` uses the
Python standard library only.

Answers can be scored with `../Verifier` (the `answer` field). The paper counts GPT tokens as API
input (with search results) plus output (with reasoning), and Gemini tokens as prompt, candidate
and thought tokens; vendor token counts are not like-for-like.

## Licence

Code and prompts: Apache License 2.0 (`LICENSE`).
