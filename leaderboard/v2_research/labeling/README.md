# 50-run labelling set

These are 50 AgentLens-Bench runs: 10 tasks, each with 4 passing runs (from short to long, from different models) and 1 failing run. They are used to check which scoring method agrees with careful judgments of process quality. `build_sheet.py` makes the set (seeded, so it is reproducible).

| File | What it is |
|---|---|
| `transcripts/S01.md` … `S50.md` | Blind transcripts: the issue and every tool call. They show no model name, no outcome and no AgentLens labels. |
| `judge_prompt.md` | The rubric given to LLM judges, and to humans. |
| `sheet.csv` | The labelling sheet. The `human_*` columns are empty. |
| `key.csv` | **The answers**: run id, model, outcome, length and every method's score. Human labellers must not open it. |
| `labels/<judge>/batch_*.json` | LLM judgments, one file per batch of 10 transcripts. |
| `evaluate_labels.py` | Compares the judges with each other and with every scoring method. Writes `label_results.json`. |

## Labelling by hand

Read `judge_prompt.md`. Then, for each transcript, fill in on `sheet.csv`:

- `human_process_score`: 0–100
- `human_label`: `ideal`, `solid` or `lucky`
- `human_notes`: optional

Label without looking at `key.csv` or the LLM labels. Two independent labellers give a human agreement ceiling.

To add the human labels to the evaluation, save them as `labels/human/batch_1.json`, in the same format as the LLM batches. Then run:

```bash
python leaderboard/v2_research/labeling/evaluate_labels.py
```

## Adding another LLM judge

Give the judge `judge_prompt.md` and the transcripts. Collect JSON objects with these fields:

`sample_id, localization, reproduction, fix_grounding, verification, efficiency, process_score, label, p_pass, rationale`

Save them under `labels/<judge-name>/`. The current judges, Claude Opus 5.5 and Claude Fable 5.1, are both from the Claude family, and 17 of the 50 runs come from Claude models. A judge from another model family is the most useful addition.
