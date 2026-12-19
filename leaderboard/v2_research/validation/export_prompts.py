"""Write the exact test-generation prompt of every task, for tests written by another model family."""
import json
from pathlib import Path
import gen_tests as g
OUT = g.V / "difftests_claude"; OUT.mkdir(exist_ok=True)
ds = g.dataset()
for tid, inst in sorted(ds.items()):
    path, cmd, label = g.plan(inst)
    extra, style = "", " named test_..."
    if inst["repo"] == "django/django":
        models = g.raw(inst["repo"], inst["base_commit"], f"tests/{label}/models.py")
        extra = f"\nThe test app `{label}` has these models (tests/{label}/models.py); use them, and write django.test.TestCase classes:\n<models>\n{models[:12000]}\n</models>\n"
        style = " (methods named test_... inside django.test TestCase classes)"
    msg = g.PROMPT.format(repo=inst["repo"], issue=inst["problem_statement"][:8000], patch=inst["patch"][:12000],
                          test_patch=inst["test_patch"][:12000], extra=extra, path=path, cmd=cmd, style=style)
    d = OUT / tid; d.mkdir(exist_ok=True)
    (d / "prompt.txt").write_text(msg)
    json.dump({"task": tid, "path": path, "command": cmd, "chars": 0}, open(d / "plan.json", "w"))
print("prompts:", len(ds))
