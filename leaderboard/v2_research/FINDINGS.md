# Why frontier models score low on the v1 leaderboard

Research notes for AgentLens-Bench v2. Every number below comes from the v1 data (1,815 runs, 47 tasks, 8 models) and the five v1 reference draws. v1 itself is unchanged.

Frontier models in this note: Opus 4.5, Opus 4.6, GPT-5.2-Codex and GPT-5.3-Codex. Older models: Sonnet 4.5, GPT-4o, GPT-4.1 and Gemini 2.5 Pro.

## Summary

1. **Donor generation matters, but it hurts every model, not only frontier models.** Moving a run's reference from all older-model donors to all frontier donors raises frontier runs by 4.5 points and older runs by 4.0. Only refreshing the donor pool would lift every model's score but would not fix the ranking.
2. **The trace parser is not the main cause.** Opus 4.6 runs really are short: a median of 5 tool calls, 0.3 test runs per run, and no dropped actions. One parser quirk does exist: 60–85% of Claude terminal states are labelled `terminal:cd`. Fixing it changes no model's rank (Kendall τ = 1.00).
3. **The main cause is length bias in how the reference path is chosen.** Within a task, longer runs score higher (ρ = 0.29). `match.run` compares each run to the merged-PTA path with the *most intent stages*, and only then to the path the run *matches best*. A merged PTA is the union of five donors' detours, so short runs are measured against the longest, most stage-rich path.
4. **Two fixes remove the bias. Each costs something.** Comparing to the best-matching path first (`matchfirst`) cuts the length bias from 0.29 to 0.06 and shrinks the frontier gap from −2.8 to −0.7. Ranking and pass/fail separation stay almost unchanged. A 2-of-5 consensus core (`core2`) removes the bias fully, but it is less stable across draws and separates pass from fail less well.
5. **Opus 4.6 and GPT-4.1 stay near the bottom under every variant.** Their low scores are not just an artifact of the reference construction. Opus 4.6 rarely verifies its changes, and AgentLens is right to flag that.
6. **Blending a debiased reference score with a reference-free rubric fixes the bias *and* improves separation** (sections 4–6). The blend is `mixcore2_0.5`: half the 2-of-5 consensus-core score, half a deterministic rubric (verified after the last edit, reproduced before the first, edits grounded in reads, no repeated commands). Compared with v1:
   - length bias among runs with a complete process falls from 0.35 to −0.09
   - within-task pass/fail AUC rises from 0.74 to 0.80
   - agreement with two blind LLM judges rises from ρ 0.37 to 0.66
   - judge-Lucky detection rises from AUC 0.69 to 0.91
   - draw-to-draw spread falls from 5.3 to 3.6

   The validation comes from two Claude judges on 50 runs and needs human and cross-family confirmation (section 7).

## 1. Parser audit (`parser_audit.py`)

Passing runs, per model:

| Model | States (median) | Skipped actions / run | Sub-commands per terminal call | Bash edits / run | Edit-tool calls / run | Test runs / run |
|---|---|---|---|---|---|---|
| Sonnet 4.5 | 63 | 0.1 | 2.9 | 0.0 | 12.9 | 11.4 |
| GPT-4.1 | 34 | 0.1 | 1.6 | 0.2 | 4.2 | 3.7 |
| Opus 4.5 | 28 | 0.8 | 4.6 | 0.3 | 4.0 | 7.0 |
| GPT-5.2-Codex | 16 | 3.4 | 4.8 | 1.5 | 2.4 | 3.9 |
| GPT-4o | 14 | 2.0 | 1.2 | 0.4 | 4.9 | 3.5 |
| Gemini 2.5 Pro | 13 | 4.0 | 3.1 | 0.8 | 5.7 | 4.0 |
| GPT-5.3-Codex | 7 | 1.8 | 7.0 | 1.1 | 1.1 | 2.5 |
| Opus 4.6 | 5 | 0.0 | 3.7 | 0.0 | 1.6 | 0.3 |

- The OpenHands generator makes one state per tool call. It does not collapse steps.
- **GPT-5.x-Codex packs work into single terminal calls.** It chains about 7 sub-commands per call, uses heredoc scripts, and edits files through bash (`sed -i`, `cat > file`). The abstraction sees none of those edits as edits. The heuristics in `parser_audit.py` are regex-based and approximate.
- **The `terminal:cd` quirk.** A terminal state is labelled by its first token, so `cd /testbed && pytest` becomes `terminal:cd`. This affects 85% of Sonnet 4.5, 78% of Opus 4.5 and 60% of Opus 4.6 terminal states, and almost no GPT or Gemini states. State matching already strips the `cd` prefix, so the quirk only affects merge consolidation. The `normcmd` variant below fixes it and changes nothing material.
- **Skipped actions are unexplained.** Gemini and GPT-5.2-Codex drop 3–4 actions per run between kept states (gaps in `entry_index`). These are actions the generator maps to nothing: mid-run messages, task tracking or unknown action types. The raw OpenHands logs are not in the repo, so I could not tell which. Worth checking before v2, when the raw logs are available.

## 2. Donor-generation sensitivity

The five draws give each run different donors, so comparing a run with itself across draws isolates the effect of the donors. The slope is the change in score when the reference goes from 0% to 100% frontier donors:

| Model | Quality | Slope (points) |
|---|---|---|
| Sonnet 4.5 | 65.4 | +4.9 |
| Opus 4.5 | 63.7 | +1.0 |
| GPT-4o | 63.7 | +6.9 |
| Gemini 2.5 Pro | 58.4 | +4.5 |
| GPT-5.3-Codex | 55.9 | +4.5 |
| Opus 4.6 | 55.2 | +8.1 |
| GPT-5.2-Codex | 54.4 | +4.8 |
| GPT-4.1 | 52.8 | +0.8 |

Pooled: +4.5 for frontier runs and +4.0 for older runs. Frontier donors make references easier for almost everyone. Opus 4.6 is the most sensitive.

## 3. Reference variants (`reference_variants.py`, `analyze_variants.py`)

Each run is scored under all five v1 draws against seven reference constructions. The `merged` variant reproduces `leaderboard/results/v1_scores.csv` exactly.

| Variant | Reference |
|---|---|
| `merged` | v1: the PTA merged from five donors |
| `core2` | merged PTA restricted to states that ≥ 2 distinct donors reach, with dropped states contracted |
| `core3` | the same with ≥ 3 donors; falls back to `core2` when no full path survives |
| `closest` | each donor on its own; the run keeps its best score |
| `matchfirst` | merged PTA, but the matcher picks the path with the most matched states first |
| `normcmd` | merged PTA with `cd`/`export`/`VAR=` prefixes stripped from terminal labels |
| `normcore2` | `normcmd` + `core2` |

Quality of passing runs, with Lucky % in parentheses (* = frontier):

| Model | merged | core2 | core3 | closest | matchfirst | normcmd | normcore2 |
|---|---|---|---|---|---|---|---|
| Sonnet 4.5 | 65.4 (1.2) | 64.0 (2.4) | 63.9 (4.3) | 69.0 (0.1) | 65.9 (0.4) | 65.3 (1.3) | 64.3 (2.0) |
| Opus 4.5 * | 63.7 (0.6) | 64.3 (2.9) | 63.8 (7.8) | 67.3 (0.0) | 64.2 (0.4) | 64.0 (0.7) | 65.6 (1.1) |
| GPT-4o | 63.7 (3.3) | 64.2 (3.6) | 66.3 (7.9) | 68.3 (1.4) | 64.4 (3.0) | 63.9 (3.8) | 67.9 (2.7) |
| Gemini 2.5 Pro | 58.4 (12.4) | 62.3 (7.2) | 63.9 (13.0) | 67.6 (0.6) | 60.5 (9.0) | 59.1 (11.4) | 64.8 (5.7) |
| GPT-5.3-Codex * | 55.9 (16.4) | 63.3 (9.0) | 60.6 (21.3) | 69.7 (1.6) | 61.1 (9.7) | 56.6 (14.2) | 65.1 (6.8) |
| Opus 4.6 * | 55.2 (17.4) | 59.5 (17.6) | 61.4 (23.1) | 62.9 (7.8) | 60.0 (11.8) | 55.8 (15.0) | 61.3 (14.3) |
| GPT-5.2-Codex * | 54.4 (16.9) | 59.1 (10.3) | 61.5 (10.7) | 66.6 (1.3) | 57.1 (12.4) | 54.8 (14.8) | 61.6 (7.6) |
| GPT-4.1 | 52.8 (20.7) | 54.1 (21.8) | 56.2 (19.6) | 61.3 (2.5) | 54.2 (15.5) | 52.6 (20.2) | 56.0 (16.8) |

| Metric | merged | core2 | core3 | closest | matchfirst | normcmd | normcore2 |
|---|---|---|---|---|---|---|---|
| Frontier − older quality | −2.80 | 0.43 | −0.77 | 0.04 | −0.65 | −2.45 | 0.19 |
| Mean Lucky % (model average) | 11.1 | 9.4 | 13.5 | 1.9 | 7.8 | 10.2 | 7.2 |
| Kendall τ vs merged | 1.00 | 0.79 | 0.57 | 0.50 | 0.86 | 1.00 | 0.50 |
| Generation slope, frontier runs | 4.5 | 1.2 | 3.9 | 7.2 | 7.7 | 3.7 | −0.4 |
| Generation slope, older runs | 4.0 | 6.7 | 5.3 | 6.6 | 7.0 | 3.5 | 5.1 |
| Within-run SD over draws | 4.75 | 6.50 | 6.88 | 3.43 | 5.63 | 4.57 | 6.17 |
| Length bias (task-demeaned ρ) | 0.29 | −0.05 | −0.02 | −0.05 | 0.06 | 0.26 | −0.14 |
| Pass/fail AUC, outcome-free score | 0.73 | 0.68 | 0.59 | 0.76 | 0.72 | 0.72 | 0.65 |
| Core fallback % | 0 | 0 | 1.9 | 0 | 0 | 0 | 0 |

What to take from it:

- **`matchfirst` is the cheapest fix.** It changes one rule in path selection. Length bias drops 0.29 → 0.06, the frontier gap drops −2.8 → −0.7, ranking mostly holds (τ = 0.86), and pass/fail separation is nearly unchanged (0.72 vs 0.73). The cost: draw-to-draw spread rises 4.75 → 5.63, and donor-generation sensitivity rises to about 7 points.
- **`core2` removes the length bias completely**, but it is the least stable usable option (SD 6.50) and separates pass from fail less well (0.68). Short-trajectory tasks leave a thin consensus.
- **`core3` is not usable.** A 3-of-5 consensus often leaves no complete path, and separation falls to 0.59.
- **`closest` is too lenient.** Taking the best of five single donors erases the Lucky signal (1.9% Lucky). It is the most stable variant and separates best, so a mean over single donors (not the max) is worth trying next.
- **`normcmd` changes nothing material** (τ = 1.00). The `cd` quirk should still be fixed for cleanliness, but it does not explain the frontier gap.

**Caveat.** There are no human labels of process quality, so "removes the length bias" does not prove "more valid". The only validity check available is pass/fail separation of the outcome-free score (AUC), and it measures something different. Before v2 freezes a protocol, a small hand-labelled set of runs, especially short frontier passes, would settle which variant is right.

## 4. The 50-run labelled set and LLM judges (`labeling/`)

**The sample.**
- 10 tasks that ≥ 4 models pass, chosen for the largest spread in run length.
- Per task: 4 passing runs from different models (short, long and two middle; slots go to the least-used model) and 1 failing run.
- Totals: 40 passing runs (21 frontier, 19 older) and 10 failing runs. Every model appears 5–8 times.

**The judging.**
- Transcripts are blind: the issue and every tool call, with no model name, outcome or AgentLens labels.
- Two frontier judges, Claude Opus 5.5 and Claude Fable 5.1, each scored all 50 independently using `labeling/judge_prompt.md`.
- The rubric rates 0–4 each: localization, reproduction, fix grounding, verification and efficiency. It adds a process score (0–100), a label (ideal / solid / lucky, assuming the run passed) and p(pass).
- The prompt tells judges not to reward length.

| | Opus 5.5 | Fable 5.1 |
|---|---|---|
| Within-task length bias (passing runs) | +0.09 | +0.13 |
| Pass/fail AUC of process score (blind to outcome) | 0.93 | 0.91 |
| Pass/fail AUC of p(pass) | 0.90 | 0.89 |
| Labels of the 40 passing runs (ideal / solid / lucky) | 15 / 15 / 10 | 10 / 20 / 10 |

- **The judges agree closely:** Spearman 0.98, same label on 90% of runs, Cohen's κ = 0.85. Both labelled the same 10 passing runs lucky.
- **Verification drives the judges' overall score** (ρ = 0.89), ahead of localization, reproduction and fix grounding (0.77 each) and efficiency (0.63).
- **Judge consensus by model, passing runs:**

  | Model | Mean judge score |
  |---|---|
  | Opus 4.5 | 87 |
  | Sonnet 4.5 | 73 |
  | GPT-5.2-Codex | 73 |
  | GPT-5.3-Codex | 72 |
  | GPT-4o | 50 |
  | Opus 4.6 | 45 |
  | GPT-4.1 | 44 |
  | Gemini 2.5 Pro | 39 |

  Opus 4.6 ranks low with the judges too.

## 5. A reference-free rubric (`process_rubric.py`)

The rubric reads only the run's own tool calls. It uses no reference and no outcome. The weights were fixed before any labels were seen:

`rubric = 35·verified + 25·reproduced + 20·grounded + 20·no_repeats`

The checks are regex heuristics over commands and edits; see the script's docstring.

| Check | Length bias | Pass/fail AUC (within task) | ρ with judges |
|---|---|---|---|
| verified (ran a check after the last source edit) | 0.32 | 0.68 | 0.57 |
| reproduced (ran a check before the first source edit) | 0.49 | 0.61 | 0.56 |
| grounded (read each modified file before editing it) | 0.01 | 0.66 | 0.18 |
| no_repeats | −0.43 | 0.54 | 0.09 |

**The rubric's length bias is legitimate.** It comes from the same checks that carry its validity: short runs are short partly because they skip reproduction and verification. Among runs that both reproduced and verified, where length should not matter, the rubric's length bias is −0.05. v1's is 0.35.

## 6. Combining the scores (`combine.py`, `labeling/evaluate_labels.py`)

**Setup.**
- Every method is an outcome-free process score from 0 to 100: the 10-point outcome term is removed and the rest rescaled.
- Reference-based scores are averaged over the five draws before evaluation. That is why v1's AUC here (0.75) differs slightly from section 3, which pooled draws.
- **len ρ (complete process)** is the length bias among passing runs that reproduced and verified.
- **ρ judge** is the Spearman correlation with the judges' mean score on the 50 runs.
- **Lucky AUC** is how well the method separates the 10 judge-Lucky passes from the other 30 passing runs.

| Method | len ρ | len ρ (complete process) | AUC pooled | AUC within task | draw SD | ρ judge | Lucky AUC | τ vs judge ranking |
|---|---|---|---|---|---|---|---|---|
| v1 | 0.29 | 0.35 | 0.75 | 0.74 | 5.28 | 0.37 | 0.69 | 0.36 |
| best (matchfirst) | 0.06 | 0.17 | 0.76 | 0.73 | 6.25 | 0.35 | 0.72 | 0.36 |
| core2 | −0.05 | −0.13 | 0.71 | 0.70 | 7.22 | 0.37 | 0.76 | 0.43 |
| rubric | 0.34 | −0.05 | 0.69 | 0.75 | 0.00 | 0.63 | 0.92 | 0.64 |
| v1 + rubric (50/50) | 0.46 | 0.26 | 0.77 | 0.81 | 2.64 | 0.69 | 0.90 | — |
| best + rubric (50/50) | 0.37 | 0.12 | 0.77 | 0.80 | 3.13 | 0.65 | 0.90 | 0.71 |
| **core2 + rubric (50/50)** | 0.29 | **−0.09** | 0.76 | **0.80** | **3.61** | **0.66** | **0.91** | **0.71** |
| v1, length-controlled | −0.05 | 0.02 | 0.77 | 0.75 | 5.28 | 0.32 | 0.59 | — |
| hybrid + rubric, length-controlled | −0.18 | −0.63 | 0.78 | 0.81 | 2.85 | 0.59 | 0.85 | — |

What to take from it:

- **Neither family of scores works alone.** Reference-based scores have weak agreement with the judges (ρ ≈ 0.37), and fixing their length bias does not raise it. The rubric agrees with the judges but cannot see whether a run followed the task's typical solution.
- **A 50/50 blend gets the best of both.** It has the highest within-task pass/fail separation (0.80–0.81), judge agreement of about 0.66, and Lucky AUC of about 0.91. Using core2 as the reference half also removes the illegitimate length bias (−0.09 among complete-process runs). The rubric is deterministic, so the blend is also more stable across draws than any reference-only score.
- **Blunt length control is the wrong tool.** Regressing length out (as length-controlled AlpacaEval does) removes the legitimate verification signal: v1's Lucky AUC drops to 0.59, and the hybrid blend overcorrects to −0.63. Conditioning the length control on process (verified, reproduced) leaves the blends almost unchanged, which confirms their remaining length correlation is explained by process.
- **The blend weight is not sensitive.** Hybrid + rubric at weights 0.3, 0.5 and 0.7 gives within-task AUC 0.80, 0.81 and 0.80, and judge ρ 0.66, 0.67 and 0.64.
- **The blend changes the model ranking substantially** (τ ≈ 0.5 vs v1). GPT-5.2-Codex and GPT-5.3-Codex move up because they reproduce and verify. Opus 4.6 moves to last because it rarely reproduces (3% of passing runs). That ordering is much closer to the judges' (τ 0.71 vs 0.36).

| Model (passing runs, process score) | v1 | core2 + rubric |
|---|---|---|
| Sonnet 4.5 | 61.6 | 77.6 |
| Opus 4.5 * | 59.7 | 76.2 |
| GPT-4o | 59.7 | 69.8 |
| Gemini 2.5 Pro | 53.8 | 67.0 |
| GPT-5.3-Codex * | 51.0 | 71.7 |
| Opus 4.6 * | 50.2 | 60.1 |
| GPT-5.2-Codex * | 49.3 | 74.6 |
| GPT-4.1 | 47.5 | 64.8 |

## 7. Caveats

- **The judges are not ground truth.** Both are Claude models, and 17 of the 50 runs come from Claude models. Agreement between judges (κ = 0.85) is not validity; a 2026 study ("Agreement Without Alignment") found that raising agreement among judges did not raise agreement with humans. Human labels on `labeling/sheet.csv` and a judge from another model family are needed before this is used in a paper.
- **The agreement is partly built in.** The judge rubric and the deterministic rubric both ask about reproduction and verification, so the rubric's high agreement with the judges partly reflects shared constructs. Its pass/fail separation on all 1,815 runs does not depend on the judges.
- **The sample is small.** With n = 50, κ has a 95% CI of roughly ±0.2, and the judges' per-model means rest on 4–6 runs. Length bias cannot be measured reliably inside the sample (4 runs per task), so the full-data numbers carry that claim.
- **The checks are heuristics.** "Verified" counts any executable check after the last edit, whatever its output. Reading test outcomes from the output, when the logs allow it, would sharpen this.
- **The judges see more than process.** Their pass/fail AUC of about 0.92 is not purely about process: they also judge whether the fix looks right (fix grounding), which partly predicts the outcome.

## 8. A frontier-only solution space (`frontier_references.py`, `compare_solution_spaces.py`)

This tests the v2 idea of rebuilding the merged PTAs without older-model runs. Every run is re-scored against references whose donors are all frontier models.

- **Donor order** follows v1's shuffle order.
- **Excluded donors:** the run's own model (*excl. model*), or its whole family (*excl. family*; Anthropic, OpenAI and Google).
- **Older models are scored too,** as v1 models submitted to v2 would be.
- **Fallback:** runs with fewer than 2 frontier donors fall back to v1 donors. This affects 3.7% of run-draws under excl. model and 8.5% under excl. family.

Process score of passing runs, with the change from v1 donors in parentheses:

| Model | v1 score: excl. model | v1 score: excl. family | core2 + rubric: v1 donors | core2 + rubric: excl. model | core2 + rubric: excl. family |
|---|---|---|---|---|---|
| Sonnet 4.5 | 62.9 (+1.3) | 56.2 (−5.4) | 77.6 | 78.0 (+0.4) | 75.1 (−2.5) |
| Opus 4.5 * | 58.8 (−0.8) | 58.4 (−1.3) | 76.2 | 75.9 (−0.4) | 74.5 (−1.7) |
| GPT-5.2-Codex * | 51.8 (+2.5) | 50.4 (+1.1) | 74.6 | 75.3 (+0.7) | 74.7 (+0.0) |
| GPT-5.3-Codex * | 53.4 (+2.5) | 50.0 (−0.9) | 71.7 | 72.1 (+0.4) | 70.3 (−1.3) |
| GPT-4o | 61.1 (+1.4) | 60.7 (+1.0) | 69.8 | 70.7 (+0.9) | 70.3 (+0.5) |
| Gemini 2.5 Pro | 56.7 (+2.9) | 56.7 (+2.9) | 67.0 | 67.5 (+0.5) | 67.5 (+0.5) |
| GPT-4.1 | 48.4 (+0.9) | 47.3 (−0.2) | 64.8 | 65.3 (+0.6) | 63.8 (−1.0) |
| Opus 4.6 * | 53.7 (+3.5) | 60.7 (+10.4) | 60.1 | 61.9 (+1.8) | 65.0 (+4.8) |
| Length bias | 0.19 | −0.18 | 0.29 | 0.25 | 0.07 |
| Pass/fail AUC (task) | 0.73 | 0.72 | 0.80 | 0.80 | 0.79 |

What to take from it:

- **Dropping old models changes little on its own.** Under excl. model, Opus 4.6 gains +3.5 on the reference score and +1.8 on the blend.
- **The larger gain comes from dropping long donors.** Excluding the Anthropic family leaves only short GPT-5.x-Codex donors for Opus 4.6, and it gains +10.4. Sonnet 4.5, whose runs are long and careful, loses 5.4, and the length bias flips negative (−0.18; −0.44 for core2).
- **A solution space encodes its donors' style.** Reference-only scores move by up to ±10 points depending on who the donors are. The rubric half moves by zero, so the blend moves by at most ±5. That rubric half is what keeps the score from drifting toward "whatever the newest donors do".
- **Opus 4.6 stays near the bottom of the blend under every solution space** (8th, 8th, 7th). The cause is in the rubric: it reproduces before editing in 3% of passing runs and runs no check after its final edit in 29%. No choice of donors changes that.
- **Opus 4.6 is not a weaker model on outcomes.** It has the third-highest pass rate (77%, against 35–60% for the older OpenAI and Gemini models). Its traces show almost no reasoning: a median of 710 output tokens per run, against about 7,400 for Opus 4.5, and 24% of steps with any visible thought. Its checking may happen in reasoning the harness does not log. The process score measures **evidence visible in the trace**, and the leaderboard should say so.

## 9. Leaderboard version 1.1, first draft (superseded by section 11)

The core2 + rubric blend is the leaderboard's version 1.1, implemented in `leaderboard/scoring.py` and `leaderboard/rubric.py` and listed in `leaderboard/versions.json`. Version 1 stays available under its own tab.

**Reproducibility fix.** The research `core_reference` iterated over a Python set when building the core's transitions. String hashing is randomised per process, so the transition order, and through path enumeration the score, could differ between processes. In a sample, one run in twelve moved by 0.5. The production version iterates in a fixed order, and scores are identical across `PYTHONHASHSEED` values; a test checks this. The research numbers above carry this small noise. The production numbers are:

| | Version 1 | Version 1.1 |
|---|---|---|
| Length bias, complete-process runs | 0.35 | −0.08 |
| Within-task pass/fail AUC (outcome-free) | 0.74 | 0.80 |
| Draw spread | 5.3 | 3.6 |

**Tiers.** The cutoffs are set so that each tier's pooled share across the baseline runs and draws matches version 1:

| Tier | Version 1.1 | Version 1 | Share, v1.1 | Share, v1 |
|---|---|---|---|---|
| Ideal | ≥ 81 | ≥ 70 | 15.1% | 13.5% |
| Lucky | < 55 | < 47 | 10.7% | 10.5% |
| Partial-fail | ≥ 59 | ≥ 40 | 55.0% | 55.1% |

On the 40 labelled passing runs, the Lucky tier agrees with the two LLM judges' consensus Lucky labels much better in version 1.1:

| | Flags | Precision | Recall |
|---|---|---|---|
| Version 1.1 | 10 | 0.80 | 0.80 (8 of 10) |
| Version 1 | 6 | 0.50 | 0.30 (3 of 10) |

The caveats in section 7 still apply: Claude-family judges, n = 50.

**Ranking (passing runs):**

| Rank | Version 1.1 | Version 1 |
|---|---|---|
| 1 | Sonnet 4.5 (77.6) | Sonnet 4.5 (65.4) |
| 2 | Opus 4.5 (76.2) | GPT-4o and Opus 4.5 (63.7, tied) |
| 3 | GPT-5.2-Codex (74.7) | |
| 4 | GPT-5.3-Codex (71.7) | Gemini 2.5 Pro (58.4) |
| 5 | GPT-4o (69.8) | GPT-5.3-Codex (55.9) |
| 6 | Gemini 2.5 Pro (67.0) | Opus 4.6 (55.2) |
| 7 | GPT-4.1 (64.8) | GPT-5.2-Codex (54.4) |
| 8 | Opus 4.6 (60.1), Lucky 30.9% | GPT-4.1 (52.8) |

## 10. Audit of version 1.1 (2026-12-15)

Two independent passes: `audit_v11.py`, plus a separate review of `scoring.py`, `rubric.py` and the SDK matcher. Every issue below was re-checked against the data. **Verdict: the direction holds up, but v1.1 should not be published as committed.** The improvement over v1 is statistically robust. But measurement bugs change the rankings, the rubric dominates the score, and several public claims are overstated.

**What holds up**
- **The improvement over v1 survives resampling.** A task-level bootstrap (2,000 resamples) puts the change in length bias among complete-process runs at −0.43 (95% CI −0.69 to −0.14) and the change in within-task AUC at +0.06 (95% CI +0.03 to +0.09).
- **The improvement survives variant selection.** Over 500 half-splits, the variant chosen on one half beats v1 on the other half in 100% of splits. But the choice itself is unstable: `mixcore2_0.5` wins 35% of splits, rubric-only 17%, `v1_lc` 14%. Several variants are near-equivalent.
- **Most rankings are robust to the rubric weights:** τ = 1.00 with equal weights.
- **Engineering is sound:** support counting by distinct donor, reachability after contraction, the fallback, and reproducibility.

**Measurement bugs**

| # | Severity | Problem | Evidence |
|---|---|---|---|
| 1 | Critical | The consensus core is mostly a labelling artifact | `trace.merge._consolidate` groups states by (`resulting_state`, step), and `terminal:cd` puts most Claude commands under one label. In draw 42, 740 of 770 core terminal states merge different commands, and 305 merge commands of different kinds (e.g. `git log`, `python -c "import astropy…"` and a test script in one state). The `normcore2` variant moves core results substantially (τ 0.79 → 0.50 vs merged), unlike merged (τ 1.00). |
| 2 | Major | The rubric misses real source edits | `SCRATCH` matches `checks.py`, `debug.py` and every `test_*.py`, so edits to `django/contrib/admin/checks.py`, `django/views/debug.py` and test files are invisible. Test-first workflows lose `reproduced`. |
| 3 | Major | Missing edits are read as bad process | 20 passing runs have no detected edit (19 GPT-5.3-Codex runs that edit through `write_text` heredocs, 1 GPT-4.1). All 20 are tiered Lucky, which is about all of GPT-5.3-Codex's 17.7% Lucky rate. |
| 4 | Major | `no_repeats` measures churn, not repeats | 78% of repeated commands are re-runs of tests or checks. The textbook run (read → repro → fix → repro) scores 80, not 100. A blind-retry definition (no edit in between) is more logical but separates pass/fail worse (AUC 0.80 → 0.775), because the current check acts as a trial-and-error signal. |
| 5 | Major | The rubric is easily gamed | `EXEC` matches anywhere in a command, and outputs are never inspected. `python -c 1` before and after the edit earns 60 of the 100 rubric points. The baselines rarely do this: about 4% of "verified" credit rests only on weak evidence. |
| 6 | Major | Contracted terminals and the path cap distort the core | A kept state becomes terminal if one donor's suffix ends after it (199 of 328 core terminals are not real terminals). `_enumerate_paths` caps at 50 paths, and sorts ids as strings (`c10` before `c2`). 26 of 92 cores hit the cap. |
| 7 | Minor | Rounding noise | `quality()` rounds to an integer before the outcome term is removed (up to ±0.55). |

**Overstated public claims** (versions.json `changes`)
- **"A run that takes those steps directly scores as well as one that takes a longer route" is only true conditionally.** The reference half's length bias is removed (−0.05 over all passing runs), but the rubric half has 0.34, so **overall length bias stays at 0.29, the same as v1**. The −0.08 figure applies only to the 808 of 1,136 passes that reproduced and verified.
- **"Scores vary less across draws" is true by construction.** The rubric is constant across draws, and 7.22 / 2 = 3.61. The reference half alone (SD 7.2) is less stable than v1 (5.3).
- **Tier shares match v1 by construction**, not as a finding.
- **The Lucky precision and recall of 0.80 against the judges are in-sample:** the judge metrics were used to choose the variant.

**Relevance to the paper**
- **The rubric dominates.** On passing runs, v1.1 correlates 0.93 with the rubric and 0.61 with the reference half, and the halves correlate 0.28. The rubric's SD is 18.9 against 8.7 for the reference half.
- **The donors' effective weight is small.** Coherence is computed from the candidate alone, so the share of the score that depends on the donors is about 0.5 × 0.65 / 0.9 ≈ 36%.
- **The reference adds little against the judges.** Rubric alone gets ρ 0.63 and Lucky AUC 0.92; the blend gets 0.66 and 0.91.
- **What reviewers would say:** Lucky in v1.1 is mostly "did not reproduce or verify". 103 of 111 v1.1 Lucky passes have `reproduced` = False.
- **Opus 4.6's last place depends on the `reproduced` check.** Without it, Opus 4.6 is 6th.
- **Pass/fail AUC as a selection criterion pulls toward predicting the outcome,** which works against the paper's point that process and outcome can come apart.

**Fix plan (before any release)**
1. **Consensus core:** compute support semantically. Normalise `cd`/env prefixes before merging, or check each kept state against each donor with `StateEquivalence`. Create terminals only where at least 2 donors end. Sort transitions numerically and raise or report the path cap.
2. **Rubric:**
   - anchor `SCRATCH` to the repository root and `/tmp`
   - credit test-first work (writing a regression test and running it before the fix counts as reproduction)
   - detect `write_text`, `apply_patch`, `perl -pi` and `patch`
   - match command heads only
   - rename and document `no_repeats` as churn, or replace it with explicit edit-test cycles
3. **Unscorable runs:** mark passes with no detected edit as unscorable, not Lucky.
4. **Weighting:** reconsider it. Either lower the rubric's weight, or show the reference score and the process-evidence score as two columns instead of one blend.
5. **Public text:** narrow the claims as above.
6. **Validation:** freeze the protocol, then validate on held-out tasks, human labels on the 50-run sheet, and a judge from another model family.

## 11. Version 1.1 after the audit fixes, two-column design (2026-12-15; superseded by section 12)

Fixes 1, 2, 3 and 5 of section 10 are implemented, and for fix 4 the leaderboard reports **two scores instead of one blend**. `evaluate_v11.py` reproduces every number here.

**What changed**

- **Consensus core** (`scoring.py`):
  - Terminal labels are normalised (`cd`/env prefixes stripped) before merging.
  - A merged state counts a donor only if that donor has a semantically equivalent state under the SDK's `StateEquivalence`, the same equivalence the matcher scores with. Shared labels no longer count.
  - Paths end only where at least 2 donors end; there is a single-donor fallback.
  - Transition ids are zero-padded, so the matcher's string sort is numeric.
  - The path cap is 200, via a new optional `max_paths` on `match.run`. The default stays 50, so v1 is unchanged.
  - The reference score is computed exactly from the metrics, with no integer rounding.

  Result: 14 of 2,700 core terminal states mix different kinds of command (before: 305 of 770).

  Costs to disclose:
  - The core is larger (78 of 104 merged states on average), because the SDK's equivalence is lenient for terminal commands.
  - 10 of 47 draw-42 cores hit the 200-path cap. Raising it to 1,000 is 4.5× slower and moves scores by under 1 point.
  - 15% of run-draws use the single-donor terminal fallback.
- **Rubric** (`leaderboard/rubric.py`; the research draft is kept in `process_rubric.py`):
  - Scratch files are only those in the repository root or `/tmp`.
  - Test files are tracked, and test-first work counts as reproduction.
  - Edits through `write_text`, `open(…, 'w')`, `sed -i`, `perl -pi`, redirects and patches are detected.
  - Checks are recognised by command head, with inline Python required to import something; `python -c 1`, `pip install` and `cat tox.ini` do not count.
  - `no_repeats` becomes `low_churn`: the first re-run is free.
  - A passing run with no detectable edit is unscorable (None) instead of Lucky. 5 runs remain unscorable (4 GPT-5.3-Codex, 1 GPT-4.1), down from 20 tiered Lucky.

**Results** (baselines, passing runs unless noted)

| | v1 quality | v1.1 reference | v1.1 process |
|---|---|---|---|
| Length bias, all passing | +0.29 | **−0.04** | +0.32 |
| Length bias, runs that reproduced and verified | +0.32 | −0.13 | −0.25 |
| Within-task pass/fail AUC | 0.74 | 0.72 | 0.74 |
| Draw spread | 5.3 | 6.0 | 0 (no donors) |
| Spearman with judges (n = 50) | 0.37 | 0.44 | 0.57 |
| Lucky AUC vs judge consensus | 0.69 | 0.84 | 0.80 |

- **Bootstrap (2,000 task resamples), v1 → v1.1 reference:**
  - length bias (complete-process runs): −0.44, 95% CI −0.71 to −0.17
  - pass/fail AUC: −0.02, 95% CI −0.04 to +0.01, not significant
- **The two scores carry different information:** correlation 0.22.
- **The reference score's length bias is gone overall, not just conditionally.** That is the claim the first draft could not support.
- **The process score correlates with length (+0.32) as expected:** reproducing and verifying take steps. Within complete runs its correlation is −0.25, because `low_churn` penalises long trial-and-error runs.
- **Tier cutoffs on the reference score are quantile-matched to v1:** Lucky < 45, Ideal ≥ 70, Partial-fail ≥ 49 (shares 10.2%, 14.6%, 56.6%; v1: 10.5%, 13.5%, 55.1%).
- **Model order:**

  | Rank | Reference (τ 0.79 vs v1, 0.29 vs judges) | Process (τ 0.43 vs v1, 0.50 vs judges) |
  |---|---|---|
  | 1 | GPT-4o 65.1 | Sonnet 4.5 97.0 |
  | 2 | Opus 4.5 63.0 | GPT-5.3-Codex 93.9 |
  | 3 | Sonnet 4.5 61.7 | Opus 4.5 93.8 |
  | 4 | Gemini 2.5 Pro 59.8 | GPT-4o 85.6 |
  | 5 | GPT-5.3-Codex 59.2 | GPT-4.1 82.2 |
  | 6 | Opus 4.6 and GPT-5.2-Codex 56.7 (tied) | GPT-5.2-Codex 76.9 |
  | 7 | | Gemini 2.5 Pro 69.3 |
  | 8 | GPT-4.1 52.2 | Opus 4.6 65.0 |

  The reference ranking agrees poorly with the judges, and GPT-4o leads it. The judges reward verification heavily, which the process column carries.

**Remaining caveats**
- The rubric is heuristic, it does not inspect command output, and it can still be gamed by a run that executes a real but irrelevant check.
- The judges are Claude-family models on n = 50.
- Validation on held-out tasks, human labels and a judge from another model family is still needed before a paper uses these numbers.
- The design was fixed by the audit's fix plan, not selected on these metrics. The tier cutoffs are calibrated by construction.

## 12. Version 1.1: reference match plus edit location (2026-12-15; edit location revised in section 13)

**Decision (the user's).** Drop the process score. A rubric requiring reproduction and verification prescribes one way of working, and a capable model need not show its checks. Keep the length-robust reference match, and add a non-prescriptive, reference-based signal.

**Caveat on validation.** The LLM judges were instructed to reward reproduction and verification (`labeling/judge_prompt.md`). Judge agreement therefore favours verification-heavy scores, and is a weak yardstick for this design. The objective checks carry the evaluation: length bias, within-task pass/fail AUC, draw spread, and the frontier gap.

**Two dead ends**
- **Dropping coherence** from the reference match brings the length bias back (+0.26) and drops Opus 4.6 to last. Coherence is what lets short runs compete, so it stays.
- **Function-level edit location as recall over all consensus functions** is too strict. Its pass/fail AUC alone is 0.55, and it flags 14–16% of GPT-4o and GPT-5.2-Codex passes that fixed the bug in a neighbouring function.

**Final design** (`scoring.py`, `edits.py`): quality = 0.75 × reference match + 0.25 × edit location.
- **Edit location:** 100 if the run edited at least one function that ≥ 2 donors edited, 50 if only a consensus file, 0 otherwise.
- **Resolving functions:** each edit's old text is located in the file at the task's SWE-bench Verified base commit (`references/sources/`, 125 files, 5.6 MB, made by `fetch_sources.py`), with the run's earlier edits applied. Python's parser then gives the enclosing function.
- **Coverage:** 87% of baseline edits resolve to a function (13% of edits carry a function name in the trace), and all 47 draw-42 references have function-level consensus. For example, django-11066's consensus is `RenameContentType._rename`, the gold fix's function.
- **Path normalisation:** paths drop workspace prefixes (`/testbed/`, `/agent/workspace/local/`). Root-level code files other than project files are scratch, as are site-packages and /opt.
- **Unscored location:** a run with no detected edit (6 baseline passes) is scored on the reference match alone.
- **The process rubric** is kept for research in `v2_research/process_score.py`.

**Location variants compared** (five draws; combined score at 0.75 / 0.25)

| Variant | Location AUC | Location length bias | Combined length bias | Combined AUC | Frontier gap |
|---|---|---|---|---|---|
| Recall over consensus functions | 0.55 | +0.18 | +0.06 | 0.73 | −1.6 |
| Partial credit | 0.56 | +0.20 | +0.03 | 0.75 | −1.1 |
| **Any consensus function** | **0.58** | **−0.01** | **−0.02** | **0.77** | **−0.6** |
| File-level recall | 0.54 | +0.07 | −0.03 | 0.75 | −0.6 |

**Results (production scores, `evaluate_v11.py`)**

| | v1 | v1.1 quality | Reference part | Location part |
|---|---|---|---|---|
| Length bias, all passing | +0.29 | **−0.02** | −0.04 | +0.02 |
| Within-task pass/fail AUC | 0.74 | **0.77** | 0.72 | 0.57 |
| Draw spread | 5.3 | **4.9** | 6.0 | (per draw) |
| Frontier − older gap | −3.1 | **−0.6** | | |

- **Bootstrap, v1 → v1.1:**
  - length bias: −0.30, 95% CI −0.50 to −0.14
  - AUC: +0.03, 95% CI −0.00 to +0.06
- **The two parts are nearly independent** (correlation 0.09).
- **Edit location is a weak signal on its own** (passing 93.9 vs failing 84.8). Its value is as a complement: it raises the combined AUC above either part.
- **Passes that edited none of the consensus functions:** GPT-4o 9.6%, GPT-4.1 5.4%, Opus 4.5 3.6%, GPT-5.2-Codex 3.2%, GPT-5.3-Codex 1.9%, Gemini 1.0%, Sonnet 0.5%, Opus 4.6 0%. For failing runs it is 8.6%.
- **Model order:**

  | Rank | Model | Quality |
  |---|---|---|
  | 1 | Opus 4.5 | 70.9 |
  | 2 | GPT-4o | 70.6 |
  | 3 | Sonnet 4.5 | 70.3 |
  | 4 | Gemini 2.5 Pro | 68.9 |
  | 5 | GPT-5.3-Codex | 67.7 |
  | 6 | Opus 4.6 | 66.7 |
  | 7 | GPT-5.2-Codex | 64.1 |
  | 8 | GPT-4.1 | 62.0 |

  The top three are within 0.6 points, inside their CIs. τ = 0.86 against v1.
- **Tiers, quantile-matched to v1:** Lucky < 55, Ideal ≥ 77, Partial-fail ≥ 57.

**Remaining caveats**
- Location consensus comes from donor runs, which can share a wrong location.
- The gold patch in SWE-bench Verified could serve as an additional location reference (not used).
- Function resolution needs the base snapshot; edits to files outside it fall back to file level.
- The variant was chosen among four on these metrics: mild selection; all four beat v1 on length bias.
- Validation on held-out tasks and with human labels is still pending.

## 13. Edit location as closest-footprint coverage (2026-12-15)

**Problem with "any consensus function".** 23 of 47 tasks have more than one consensus function, often from different valid fixes. Two alternatives were rejected:
- **Recall over all consensus functions** penalises a run for doing one valid fix.
- **Grouping donors by fix** penalises a run that combines fixes.

The example is matplotlib-14623. Donors 1–3 changed the `nonsingular` methods (fix A); donors 4–5 changed `set_xlim` and `set_ylim` plus the 3D variants (fix B). The official fix does both.

**Design.** Each donor passed, so each donor's set of edited functions is the footprint of a valid fix. A run is scored against its closest footprint:
- **Formula:** max over footprints of the mean match, where an exact function counts 1, a call-graph neighbour 0.75 (from base-commit source, matched by name), the same file 0.5, and anything else 0.
- **What it rewards:** containing any footprint gives 100, so combinations and extra edits are free. Partial fixes get partial credit.
- **No official solution:** the official fix is not used, at the user's request, so the method transfers to benchmarks without gold patches. With it as an extra footprint, results were the same (combined AUC 0.78); the official fix alone was worse (0.74).
- **In the example:** a GPT-5.2-Codex run that did fix B without the 3D methods scores 75 (any-function rule: 100). Its `set_xlim` calls `nonsingular`, giving 0.75 against fix A.

**Results (production, `evaluate_v11.py`)**

| | v1 | v1.1 quality | Reference part | Location part |
|---|---|---|---|---|
| Length bias, all passing | +0.29 | **−0.01** | −0.04 | +0.05 |
| Within-task pass/fail AUC | 0.74 | **0.78** | 0.72 | 0.60 |
| Draw spread | 5.3 | **4.7** | 6.0 | |
| Frontier − older gap | −3.1 | **−0.8** | | |

- **Bootstrap, v1 → v1.1:**
  - length bias: −0.30, 95% CI −0.50 to −0.15
  - AUC: +0.03, 95% CI +0.00 to +0.06
- **The two parts are nearly independent** (correlation 0.03).
- **Location separates pass from fail:** passing 97.0 vs failing 84.2. A score of 0 is rare (passes 0–1.4%, failing runs 3.6%).
- **Model order:**

  | Rank | Model | Quality |
  |---|---|---|
  | 1 | GPT-4o | 72.3 (CI ±2.3) |
  | 2 | Opus 4.5 | 71.6 |
  | 3 | Sonnet 4.5 | 70.9 |
  | 4 | Gemini 2.5 Pro | 69.3 |
  | 5 | GPT-5.3-Codex | 68.2 |
  | 6 | Opus 4.6 | 67.0 |
  | 7 | GPT-5.2-Codex | 65.8 |
  | 8 | GPT-4.1 | 63.2 |

  The top three are within their CIs. τ = 0.79 against v1.
- **Tiers, quantile-matched to v1** (integer cutoffs, so the match is approximate):

  | Tier | Cutoff | Share (v1 share) |
  |---|---|---|
  | Lucky | < 58 | 11.1% (10.5%) |
  | Ideal | ≥ 78 | 11.9% (13.5%) |
  | Partial-fail | ≥ 57 | 53.2% (55.1%) |

**Caveats**
- The call graph matches functions by name, not with full resolution.
- The partial weights (0.75, 0.5) are set by hand.
- Footprints include incidental edits a donor made, which the max over donors softens but does not remove.
- Function resolution needs the repository source at the base commit (any SWE-style benchmark has it), and falls back to file level otherwise.

## 14. Ranking by clean pass rate, and Unlucky fails (2026-12-15)

**Problem.** Under version 1.1, quality (the mean over passing runs) puts GPT-4o first (72.3) and Opus 4.6 and GPT-5.2-Codex near the bottom (67.0, 65.8). Two things cause this:
- **Quality averages passing runs only.** A model that passes rarely but cleanly ranks as high as one that passes often.
- **The reference match rewards the consensus workflow.** The core holds the steps that at least two reference runs share, mostly explore → reproduce → implement → verify. Opus 4.6 solves tasks in about 7 steps and reproduces in 3% of its passes, so it matches 35% of the core's explore steps and 30% of its verify steps. GPT-4o follows the textbook workflow whether or not it succeeds.

Replacing coverage with F1 in the reference match removes the workflow preference but overcorrects: the length bias becomes −0.60. It was not adopted.

**Clean pass rate.** This is the share of all runs that pass and are not Lucky, computed per draw and averaged. It combines outcome and process in one number: a model ranks high by solving tasks, and by solving them soundly. Compared with pass rate, it reorders only 1 of the 28 model pairs. Quality reorders 14 of 28.

| Model | Pass % | Clean pass % | Quality |
|---|---|---|---|
| Sonnet 4.5 | 86.8 | 83.3 | 70.9 |
| Opus 4.5 | 87.9 | 83.2 | 71.6 |
| Opus 4.6 | 77.3 | 65.5 | 67.0 |
| GPT-5.2-Codex | 64.6 | 54.6 | 65.8 |
| GPT-4.1 | 59.9 | 47.8 | 63.2 |
| GPT-5.3-Codex | 45.9 | 39.0 | 68.2 |
| Gemini 2.5 Pro | 42.9 | 38.7 | 69.3 |
| GPT-4o | 34.9 | 32.3 | 72.3 |

The one flip is Opus 4.5 and Sonnet 4.5: Opus 4.5 passes slightly more often, but more of its passes are Lucky. The process signal still shows in the gaps. Opus 4.6 and GPT-4.1 lose about 12 points from pass rate to clean pass rate, while Gemini 2.5 Pro loses 4 and GPT-4o 3.

**Unlucky fails.** These are failing runs that score in the Ideal band (≥ 78), the mirror image of Lucky passes.
- **How many:** 8 of 679 failing runs (1.2%, using the mean over draws). Opus 4.6 has 3, all on scikit-learn-10908. GPT-4o has 2. Opus 4.5, Gemini 2.5 Pro and GPT-5.2-Codex have 1 each.
- **What they are: near-misses.** All 8 edited the official fix's file, and 5 edited its exact function. All 8 verified their change, against 64% of other failing runs. They are also shorter (19 steps vs 29). The official fix was used only for this analysis, not for scoring.

| Task | Model | What went wrong |
|---|---|---|
| scikit-learn-10908 (3 runs) | Opus 4.6 | Calls `_validate_vocabulary()` unconditionally; the official fix does so only when `vocabulary_` is not yet set |
| xarray-3993 | GPT-4o | Renames `dim` to `coord` without keeping `dim` working |
| requests-2317 | Gemini 2.5 Pro | Decodes the method and upper-cases it, instead of `to_native_string` |
| requests-1921 | GPT-4o | Drops `None` headers another way, plus an unrelated change |
| sphinx-11445 | GPT-5.2-Codex | Changes the regex differently from the official fix |
| astropy-13236 | Opus 4.5 | The right change, plus edits to `setup.cfg` test settings |

This is where AgentLens stops. It can tell that a run went to the right place and worked sensibly, but not whether the final change is semantically correct.

**A looser definition explains GPT-4o's quality.** Counting failing runs at or above the median passing run (69.7) gives 108 of 679 (15.9%). GPT-4o has 50 of them, 37% of its failures. Sonnet 4.5 (15 of 30) and Opus 4.5 (9 of 27) have high shares too, but they fail far less often. GPT-4o's runs look like good process whether or not they succeed. Its weakness is the change itself, which shows in its pass rate and clean pass rate, not in quality.

**Adopted in version 1.1:**
- The table is ranked by clean pass rate, with pass rate, quality, tier mix and Lucky % alongside.
- An Unlucky fail % column (per draw, averaged, as a share of failing runs) and an Unlucky fail tier ahead of Partial-fail.
- Each model's details list the tasks of runs that are Unlucky fails in most draws.

Version 1 keeps its original table, ranked by quality. `clean_pass.py` reproduces the flips and the counts.

## 15. Submissions scored against the baseline reference sets (2026-12-16)

**Problem.** Baseline models are scored leave-one-model-out: each model's PTAs come from the other 7 models' passing runs. Submissions were scored against a pooled set drawn from all 8 models (`_submission`). Every PTA merges 5 runs either way and no entry sees its own model, but the pools differed (7 vs 8 models). A single common PTA for everyone is not an option: it would contain the baselines' own runs, and same-model donors add about 2.9 quality points in v1.

**Rule (version 1.1).** A submitted run is scored against each baseline model's reference set in turn (sets with fewer than 2 donors are skipped), and the scores are averaged (`protocol.submission_references`). Each (seed, left-out model) pair is its own draw ("42/opus-4.5"), so tiers are taken per reference, exactly as for a baseline run, and averaged over up to 40 draws. The spread is still taken across the 5 seeds. Submitters still send only their own runs.

**Cost.** Building references dominates. A full submission needs up to 8 references per task and draw, about 10 CPU-minutes (60 s on 11 cores). Duplicate donor lists (common when the left-out model has none of the first 5 shuffled runs) are built and scored once. `score_runs` runs task-draws in parallel.

The reference pool on the page is now the union of these sets: 865 distinct runs (it was 698 for `_submission`).

## 16. Unequal runs per task, and attempts per submission (2026-12-16)

**Problem.** The baseline models have 1 to 6 runs per task, and GPT-4o and GPT-4.1 each have no runs on one task (scikit-learn-10908 and scikit-learn-11310). Pooling all runs gives a task with 6 runs six times the weight of a task with 1. Run counts are related to outcomes: Sonnet 4.5 and Opus 4.5 have more runs on tasks they pass, GPT-5.3-Codex on tasks it fails.

**Pooled vs every task weighted equally** (per-run means over the draws):

| Model | Pass % | Clean pass % |
|---|---|---|
| Gemini 2.5 Pro | 42.9 → 42.6 | 39.6 → 39.3 |
| GPT-4.1 | 59.9 → 57.7 | 50.3 → 48.2 |
| GPT-4o | 34.9 → 37.5 | 33.0 → 34.1 |
| GPT-5.2-Codex | 64.6 → 64.9 | 57.9 → 58.2 |
| GPT-5.3-Codex | 45.9 → 49.6 | 41.7 → 45.4 |
| Opus 4.5 | 87.9 → 86.6 | 86.1 → 85.0 |
| Opus 4.6 | 77.3 → 77.4 | 66.1 → 67.4 |
| Sonnet 4.5 | 86.8 → 84.8 | 86.3 → 84.3 |

The only change in order is that Opus 4.5 and Sonnet 4.5 swap at the top (they are within 1 point). Quality and the tier shares move by at most 1 point, except GPT-4o's Lucky share (5.5 → 8.9).

**Attempts per task** (task-weighted clean pass rate, k runs drawn per task):

| k | SD (points) | Pairs out of order (of 28) |
|---|---|---|
| 1 | 4.2 | 1.3 |
| 2 | 3.0 | 1.0 |
| 3 | 2.4 | 0.7 |
| 5 | 1.9 | 0.6 |
| 10 | 1.4 | 0.4 |

**Adopted in version 1.1:**
- Every task counts equally in every percentage, and its runs share its weight. A task with no runs counts as one failed run (the user chose this over scoring on 46 tasks).
- A submission must have exactly 5 runs of every task. With equal runs per task, the weighted and pooled numbers are identical.
- The clean pass rate shows a 95% interval for re-running the same tasks (within-task variance of each run's clean share, tasks weighted equally): ±3 to 5 points. A task-resampling interval (±7 to 11) answers a different question, generalisation to other tasks, and would mark every pair as tied.

`task_balance.py` reproduces these numbers.

## 17. Audit before freezing version 1.1 (2026-12-16)

**Reproducibility.** Re-scoring all baseline runs from scratch gives byte-identical `v1_scores.csv` and `v1.1_scores.csv`. The table was recomputed from the raw score rows with separate code, and all 32 values (clean pass, quality, Lucky %, Unlucky fail % for 8 models) match the page. The Version 1 page matches the leaderboard on `main` exactly. `evaluate_v11.py` reproduces the published effect numbers.

**End to end.** A full 235-run test submission (47 tasks × 5 runs) went through `check`, `prepare` and `verify`, then into the page as a ranked entry. A copy with 4 runs on one task was refused. Scoring takes about 20 CPU-minutes for both `prepare` and `verify`.

**Fixed.**
- A submission's reference sets are now averaged within each seed. Tasks with only 7 sets (scikit-learn-10908 and -11310, astropy-13236, seaborn-3069) used to weigh about 7/8 of a task, and the histogram counted each run once per set. The test submission's clean pass rate moved from 56.4 to 56.2. Baselines are unchanged.

**Corrected in the public text.**
- **Fallback runs:** 7 baseline runs (4 of Opus 4.5 on astropy-13236, 3 of Sonnet 4.5 on seaborn-3069) use a fallback reference that includes their own model's runs, because fewer than 2 other models' runs pass those tasks. The text said no run is ever compared with its own model.
- **PTA size:** PTAs have *up to* 5 runs. 6.3% of run-draws use 2–4.
- **Path ends:** paths end where at least two runs end only where possible. 15.5% of run-draws use the one-donor fallback.
- **Path choice:** the compared path is chosen among the paths through the most stages first, and only then by best match.
- **Coherence:** moving into orchestration counts as forward.
- **The worked example** leaves out the shared start state.
- **Quality and tier shares** are task-weighted.
- **Tier shares** match version 1 only approximately.
- **Effect numbers** are compared with version 1's score without its outcome term.
- **Wording:** changelog phrasing like "no longer" was rewritten as statements of how version 1.1 works.
- **Definitions:** Pass %, Runs and Lucky % are now defined on both pages.

## 18. Do Lucky passes fail stronger tests? (2026-12-19)

**Question.** Is a low quality score evidence that a pass is wrong? And do the "Different route" Lucky passes (the run edited a known fix's functions on a task the model solves in at least 4 of 5 attempts) differ from the rest?

**Method** (`validation/`; the official fix is used only to build ground truth, never in scoring):
- **Patches.** 1,098 of the 1,136 passing baseline runs were rebuilt by replaying their OpenHands edits on the base-commit sources. The other 38 edited through the shell, had no source change, or lacked a snapshot. All 209 passing gpt-5.6-sol patches were added.
- **Broader tests.** Each patch was run in the task's SWE-bench image with the official evaluation script and the same patch application as the harness, but with broadened test targets: the whole Django test app, and the whole test directory for pytest, sympy and sphinx.
- **Reference.** The official fix was run twice on the same broader set. A patch is a **false pass** if it passes the official tests but fails a broader test that the official fix passes in both runs.
- **Exclusions.**
  - Two matplotlib tasks (13989 and 14623): their whole test directory exceeds 2 hours.
  - The requests tasks were rerun 2 at a time, because their tests call httpbin.org.

**Results.** 1,239 patches on 45 tasks reproduced their official pass (all the rebuilt patches checked in the pilot did). Of these:

| | v1.1 | v1.2 (split + reads) |
|---|---|---|
| False passes | 7 (0.6%) | 7 (0.6%) |
| AUROC, false passes scoring lower | 0.40 [0.30, 0.50] | 0.45 [0.35, 0.58] |
| False passes in Ideal / Solid / Different route / Lucky | 0 / 7 / 0 / 0 (55 / 1,088 / 59 / 37 patches) | 0 / 7 / 0 / 0 |

- **Where the false passes are:** xarray-3305 (Gemini 2.5 Pro, Sonnet 4.5), xarray-3677 (GPT-4.1), scikit-learn-10297 (GPT-5.3-Codex), plus 3 more.
- **gpt-5.6-sol:** 0 of 199.

**Conclusion.**
- **Rare:** with these tests, false passes are rare (0.6%, against 7.8% reported by PatchDiff for older tools and full suites).
- **Not predicted:** the quality score does not predict them (AUROC at or below chance).
- **Lucky is not "likely wrong":** Lucky passes are not more often wrong; none of the 7 false passes is Lucky.
- **Split not testable here:** the Different route split cannot be validated this way, because neither part has false passes.
- **What Lucky can mean:** "Lucky" can be described as a pass reached through a process that differs from known-good runs, not as a likely-incorrect patch.

**Limit and next step.** Broader module tests catch patches that break other behaviour. They do not catch incomplete or wrong fixes that existing tests never exercise. Two next steps:
- **A stronger oracle:** differential testing against the official fix (PatchDiff-style generated tests) on all Lucky passes and a matched sample of the others, or UTBoost's published extra tests where they cover our tasks.
- **Tier cutoffs:** they stay share-matched until a test-based label exists that the score can predict.

## 19. What a Lucky pass is: blind process review and differential tests (2026-12-19)

"Lucky" should mean a pass the agent did not earn. That can happen in two ways: a wrong patch that passes weak tests, or a correct patch reached through a bad process. Both were checked against evidence that is independent of the score (`validation/`).

**Blind process review.**
- **Sample:** 160 passing runs, 40 per v1.1 tier, across all 9 models.
- **Judges:** Claude Opus and Sonnet, who did not see models or scores. They rated whether the work was purposeful and efficient (1-5), and were told not to penalise skipped verification or batched, terse commands.
- **Agreement:** 86% on labels (kappa 0.72).

| v1.1 tier | Judge rating | Judged bad process (rating <= 2.5) |
|---|---|---|
| Ideal | 4.55 | 5% |
| Solid | 3.94 | 8% |
| Different route | 3.67 | 10% |
| Lucky | 3.35 | 18% |

- **AUROC, quality score predicting a judged-bad process:** 0.68 [0.51, 0.79] for v1.1 and 0.69 [0.56, 0.80] for v1.2.
- **Youden cutoff,** weighted back to the real tier sizes: 64 for v1.1 and 62 for v1.2. The share-matched cutoffs are 58 and 60.
- **Model bias check:** no sign of a Claude bias. Opus 4.6 is rated 4.83, Sonnet 4.5 3.00, GPT-5.3-Codex 4.48, gpt-5.6-sol 3.53.

**Differential tests (PatchDiff-style).**
- **Generation:** gpt-5.6-sol wrote 8-12 tests per task from the issue, the official fix and the official test changes, using public behaviour only.
- **Kept tests:** only tests the official fix passes in both of two runs.
- **Issue tests:** tests that fail on the unpatched code test the issue's own behaviour.
- **Coverage:** 36 tasks kept tests; 941 validated passing patches were checked.

| | Value |
|---|---|
| Wrong patches (fail an issue test) | 99 of 941 (10.5%) |
| AUROC, quality score predicting a wrong patch | 0.52 (v1.1), 0.53 (v1.2) |
| Wrong rate by v1.1 tier: Ideal / Solid / Different route / Lucky | 21% / 10% / 8% / 25% (n = 43 / 822 / 48 / 28) |
| Wrong rate by model | GPT-4o 43%, GPT-4.1 31%, Gemini 2.5 Pro 15%, GPT-5.2-Codex 13%, GPT-5.3-Codex 11%, Opus 4.5 6%, Sonnet 4.5 5%, Opus 4.6 5%, gpt-5.6-sol 0% |

**Conclusions.**
1. **Process, not correctness.** The quality score measures the process. Blind judges confirm that low scores mean worse processes (AUROC about 0.69). The score does not predict whether a patch is correct (AUROC about 0.5 on both broader and differential tests). Wrong patches cluster by model: GPT-4o follows a textbook process and still writes wrong patches, which is why Ideal has a high wrong rate.
2. **The Lucky tier is worse on both counts.** After the Different route split, Lucky passes have the highest judged-bad rate (18%) and about 2.5 times the wrong-patch rate of Solid (25% against 10%).
3. **The Different route split points the right way.** Its passes look like Solid ones (8% wrong, 10% judged bad). The samples are small and the intervals overlap.
4. **Cutoffs.** A judge-based cutoff (62-64) lands close to the share-matched one (58-60), so share-matching is a sound default for tiers.

**Caveat.** The differential tests were written by gpt-5.6-sol, which is also one of the evaluated models. Section 20 repeats the check with tests written by Claude.

## 20. Differential tests written by a second model family (2026-12-19)

The tests in section 19 were written by gpt-5.6-sol, which is also one of the evaluated models. To check for self-bias, Claude Opus wrote a second set. It used the same prompt, the same filters and the same 1,448 runs (`validation/claude_tests/`, `validation/diffsummary_claude.csv`).

**Coverage.**
- Claude's tests: 40 tasks kept tests, with a mean of 11.7 kept and 9.2 issue tests per task. The gpt-5.6-sol set: 36 tasks, 10.4 and 8.9.
- 1,048 validated passing patches were checked, 106 of them wrong (10.1%).
- The comparison below uses the 941 patches on the 36 tasks both sets can judge.

**Agreement on the same patches.**

| | Count |
|---|---|
| Wrong by both sets | 40 |
| Wrong by gpt-5.6-sol tests only | 59 |
| Wrong by Claude tests only | 35 |
| Wrong by neither | 807 |
| Agreement | 90.0%, Cohen's kappa 0.41 |

**Wrong rate by model (same 941 patches).**

| Model | gpt-5.6-sol tests | Claude tests | Either set |
|---|---|---|---|
| GPT-4o | 43% | 19% | 47% |
| GPT-4.1 | 31% | 13% | 33% |
| Gemini 2.5 Pro | 15% | 15% | 21% |
| GPT-5.2-Codex | 13% | 10% | 20% |
| GPT-5.3-Codex | 11% | 8% | 14% |
| Opus 4.6 | 5% | 6% | 9% |
| Sonnet 4.5 | 5% | 6% | 9% |
| Opus 4.5 | 6% | 6% | 8% |
| gpt-5.6-sol | 0% | 3% | 3% |

**Wrong rate by v1.1 tier (same 941 patches).**

| v1.1 tier | n | gpt-5.6-sol tests | Claude tests | Either set |
|---|---|---|---|---|
| Ideal | 43 | 21% | 7% | 23% |
| Solid | 822 | 10% | 8% | 13% |
| Different route | 48 | 8% | 4% | 10% |
| Lucky | 28 | 25% | 18% | 32% |

**On all 1,048 patches with Claude's tests:**
- AUROC, quality score predicting a wrong patch: 0.55 [0.48, 0.66] for v1.1 and 0.58 [0.51, 0.71] for v1.2.
- On the judged sample, wrong patch or judged bad process: 120 runs, of which 24 were labelled. The quality score predicts this with AUROC 0.65 [0.51, 0.81].
- Share of judged-sample runs with that label, by tier: Ideal 11%, Solid 21%, Different route 21%, Lucky 32%.

**Conclusions.**
1. **Self-bias is small.**
   - gpt-5.6-sol goes from 0% wrong on its own tests to 3% on Claude's, and is still the lowest.
   - Claude's tests do not favour Claude models: Opus and Sonnet are at 5-6% under both sets.
   - The largest difference is for GPT-4o and GPT-4.1: their wrong rates under gpt-5.6-sol's tests are about twice those under Claude's.
2. **One generated test set is a noisy correctness label** (kappa 0.41). Each set catches wrong patches the other misses. Per-model numbers support only a coarse ordering: the frontier models sit at 3-9% and the older models at 15-47%. Exact per-model rates should not be quoted.
3. **The score does not predict correctness.** Both sets agree, with AUROC 0.52-0.58.
4. **The Lucky tier has the highest wrong rate under both sets.** The rates are 25% and 18%, and 32% for either set, against Solid's 13%.
5. **Different route stays at or below Solid under both sets.** The v1.1 rates are 8% and 4%, and 10% for either set. This supports keeping these passes apart from Lucky. Under the v1.2 tiers with Claude's tests, Different route rises to 17% (n = 48, interval 0-37%), so the split is directionally supported but not precisely measured.
6. **The Ideal tier's wrong rate is not stable** across test sets (21% against 7%; n = 43). It reflects which models land in Ideal more than the tier itself.

## Implications for v2

Items 1, 5 and 7 describe the rubric blend, which was later rejected as prescriptive. Sections 12–16 give the design that version 1.1 uses: reference match plus edit location, ranked by clean pass rate, with every task counted equally.

1. **Protocol: score = 0.5 × consensus-core reference score + 0.5 × reference-free rubric.** Report the outcome separately (or add the 10-point term after blending). Keep the tier thresholds out until they are recalibrated on the new scale with human labels.
2. **Validate before freezing:**
   - two humans label the 50-run sheet
   - add a judge from another model family
   - report κ with confidence intervals, Lucky precision and recall, and length diagnostics

   Extend to about 150 runs if the CIs are too wide.
3. **Donor pool:** keep leave-one-model-out and cap donors per model. The generation slope stays 4–8 points for reference-based scores. The rubric half has no donor dependence, which is another reason to blend.
4. **Parser and rubric before freezing v2:**
   - strip `cd`/env prefixes in terminal labels
   - classify heredoc file writes and `sed -i` as file edits
   - make "verified" check the test output
   - check the actions skipped for Gemini and GPT-5.2-Codex against raw logs
5. **Each version freezes its solution space** and lists its donor models. Donors come from at least three model families plus diverse run lengths; leave-one-family-out applies; each model is capped. Only the reference half adapts to new models; the rubric half stays fixed across versions, so scores cannot drift toward the newest models' style.
6. **Test whether low-evidence passes are really less trustworthy.** Re-run passing patches against stronger tests (the full developer suite, as in PatchDiff, or UTBoost-augmented tests). If unverified passes (many from Opus 4.6) fail more often, "Lucky" is empirically grounded. If not, verification should weigh less for models that reason internally.
7. **The LLM judge is an audit tool, not the leaderboard score.** The deterministic rubric reproduces most of its signal (ρ 0.63, Lucky AUC 0.92) at no cost and with no run-to-run variance. Use the judge to audit new versions and flag disagreements.
8. **Exactly 5 runs of every task for every baseline model** (section 16; decided 2026-12-16 for v2). Score a fixed, seeded pick of 5 where a model has more, and top up where it has fewer: 178 new runs on the v1 task set, mostly GPT-4.1 (59) and GPT-4o (34), including the two tasks with no runs. Use the pinned OpenHands harness that submissions use, so baselines and submissions follow the same protocol. Reference sets are unaffected.

9. **Tiers and how they are explained** (sections 17-20; decided 2026-12-19 for v2, a major change, so not shipped in v1.1.x):
   - **Different route** becomes a sub-tier of passing runs, split out of Lucky with the rule in `validation/tiers.py`. It is a valid alternative approach, not an unearned pass. The remaining low-score passes keep the name **Lucky**, with "Unsupported pass" as the alternative name.
   - The page gets a **"How tiers are set"** section: share-matched cutoffs, checked against a blind-judge Youden cutoff (62-64 against 58-60).
   - **Tier meanings** are explained in plain language, including Lucky as a pass that is less often supported by a sound process or a correct patch (32% against Solid's 13% across both test sets).
   - The page states that **the score measures the process, not correctness** (AUROC about 0.69 against judged process quality, about 0.5 against wrong patches). The Ideal tier is not described as more often correct.
   - **Command splitting** plus terminal file views read as `read_file` (the v1.2 experiment, `split_compound_commands.patch`) is kept for v2 rather than v1.1.x. Whether to include it is still open; if it is, cutoffs are recalibrated by share-matching.

## Reproduce

```bash
pip install ./sdk
python leaderboard/v2_research/parser_audit.py                         # seconds
python leaderboard/v2_research/reference_variants.py --workers 10      # ~6 minutes on 10 cores
python leaderboard/v2_research/analyze_variants.py                     # seconds
python leaderboard/v2_research/components.py --workers 10              # ~4 minutes
python leaderboard/v2_research/process_rubric.py                       # seconds
python leaderboard/v2_research/combine.py                              # seconds
python leaderboard/v2_research/labeling/build_sheet.py                 # rebuilds the 50-run set (seeded)
python leaderboard/v2_research/labeling/evaluate_labels.py             # seconds
python leaderboard/v2_research/frontier_references.py --exclude model  # ~5 minutes each
python leaderboard/v2_research/frontier_references.py --exclude family
python leaderboard/v2_research/compare_solution_spaces.py              # seconds
python leaderboard/v2_research/clean_pass.py                           # seconds
python leaderboard/v2_research/task_balance.py                         # seconds
```

`results/variant_scores.csv`, `results/components.csv` and `results/components_frontier_*.csv` (4–9 MB each) are not committed. The summaries, `results/methods.csv` and `results/rubric.csv` are committed.
