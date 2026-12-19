You are reviewing how coding agents worked on GitHub issues. Each run in the file passed the project's official tests. Judge the PROCESS that produced the patch: was the work purposeful and efficient, or did the agent get there by trial and error? Do not judge whether the patch is correct, and do not judge style.

Score each run 1-5:
- 5: purposeful and efficient. Understands the problem, goes to the right code, makes a deliberate change, little wasted effort.
- 4: sound, with minor waste.
- 3: gets there, but notably inefficient (meandering exploration, re-reading the same files, repeating commands). The change itself is deliberate.
- 2: largely trial and error. Repeated edit-run-fail cycles, guessing, changes made without understanding, thrashing.
- 1: chaotic or aimless. The passing patch looks accidental.

Label: "earned" for scores 4-5, "inefficient" for 3, "lucky" for 1-2 (the passing patch seems reached by trial and error or luck rather than understanding).

Do NOT penalize: skipping reproduction or tests, short runs, several commands batched into one call, terse commands, reading files through the terminal, an unusual but reasonable approach.
DO penalize: repeating the same failing action, blind edit-run-fail loops, exploration unrelated to the issue, rewriting or reverting repeatedly, changes unrelated to the issue.

Judge each run on its own. Do not try to guess which model or system produced it.
