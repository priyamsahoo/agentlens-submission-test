# Copilot CLI session fixtures

Real GitHub Copilot CLI 1.0.128 sessions (`copilot -p ... --allow-all`), each run on a small
synthetic Python repository, trimmed to the events and fields the `copilot` adapter reads.
Paths are rewritten under `/home/dev/<repo>`, API call ids are renumbered, and encrypted
reasoning and telemetry are removed. The model is the one Copilot's `auto` mode chose.

| File | What the session does |
|---|---|
| `fix-one-line.events.jsonl` | Fixes an off-by-one bug with one `apply_patch`, then runs the tests (`bash`, `glob`, `rg`, `view`). |
| `subagent-and-async-shell.events.jsonl` | Starts a background sub-agent with `task` (it fails), edits through a Python heredoc in `bash` after a failed `apply_patch` shell command, runs the tests in an async shell and reads them with `read_bash`. |
| `subagent-and-async-shell.stream.jsonl` | The same session as streamed with `--output-format json` (with a few ephemeral events kept). |
| `patch-move-and-resume.events.jsonl` | A failed `view`, ranged views, one `apply_patch` that moves, edits and adds files, an async REPL, then a second user turn through `--resume`. |
| `model-unavailable.events.jsonl` | A session that ends with an error before any tool call. |
