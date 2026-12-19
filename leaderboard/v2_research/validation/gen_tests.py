"""Generate issue-focused differential tests per task with gpt-5.6-sol (validation only; not used in scoring)."""
import concurrent.futures as cf, csv, json, re, urllib.request
from pathlib import Path
from openai import OpenAI
W = Path("/mnt/iftekhar/priyam/agentlens-lb"); V = W / "validation"; OUT = V / "difftests"; OUT.mkdir(exist_ok=True)
cfg = json.load(open(W / "llm.json"))
client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"]); MODEL = cfg["model"].split("/", 1)[1]
f = lambda v: json.loads(v) if isinstance(v, str) else v

def dataset():
    from datasets import load_dataset
    tasks = {r["task_id"] for r in csv.DictReader(open(W / "agentlens/agentlens-bench/annotations/tasks.csv"))}
    return {r["instance_id"]: r for r in load_dataset("SWE-bench/SWE-bench_Verified", split="test") if r["instance_id"] in tasks}

def test_cmd(inst):
    lines = inst["eval_script"].split("\n")
    a = next(k for k, l in enumerate(lines) if "Start Test Output" in l); b = next(k for k, l in enumerate(lines) if "End Test Output" in l)
    return [l for l in lines[a + 1:b] if l.strip()]

def plan(inst):
    """(path of the new test file in the repo, command that runs only it)"""
    cmd = test_cmd(inst)[0]; repo = inst["repo"]; toks = cmd.split()
    if repo == "django/django":
        label = next(t for t in toks if re.match(r"^[a-z_0-9]+(\.[A-Za-z_0-9]+)+$", t)).split(".")[0]
        path = f"tests/{label}/test_agentlens_diff.py"
        keep = [t for t in toks if not re.match(r"^[a-z_0-9]+(\.[A-Za-z_0-9]+)+$", t)]
        return path, " ".join(keep + [f"{label}.test_agentlens_diff"]), label
    files = [t for t in toks if t.endswith(".py") and "test" in t.rsplit("/", 1)[-1] and "/roots/" not in t and "runtests" not in t]
    d = files[0].rsplit("/", 1)[0] + "/" if "/" in files[0] else ""
    path = f"{d}test_agentlens_diff.py"
    keep = []
    for t in toks:
        if t in files or "/roots/" in t: continue
        keep.append(t)
    return path, " ".join(keep + [path]), None

def raw(repo, commit, path):
    try:
        with urllib.request.urlopen(f"https://raw.githubusercontent.com/{repo}/{commit}/{path}", timeout=60) as r:
            return r.read().decode(errors="replace")
    except OSError:
        return ""

PROMPT = """You are writing tests for a fix to an open-source Python project ({repo}).

The issue:
<issue>
{issue}
</issue>

A reference fix that is known to be correct:
<reference_fix>
{patch}
</reference_fix>

The project's own test changes for this issue (to show the test style, fixtures and imports this repository uses):
<existing_tests>
{test_patch}
</existing_tests>
{extra}
Write ONE new test file that will be saved as `{path}` and run with: `{cmd}`.

Requirements:
- 8 to 12 independent test functions{style}, each checking behaviour that the issue asks for, including edge cases the issue implies.
- Every test must pass when the reference fix is applied.
- Test only observable behaviour through public APIs. Do NOT test internal helper names, private attributes, exact error message wording, warning text, or any implementation detail that a different but correct fix could legitimately do differently.
- Do not use the network, and keep each test fast.
- Output only the complete file content in one ```python code block."""

def generate(item):
    tid, inst = item
    path, cmd, label = plan(inst)
    extra, style = "", " named test_..."
    if inst["repo"] == "django/django":
        models = raw(inst["repo"], inst["base_commit"], f"tests/{label}/models.py")
        extra = f"\nThe test app `{label}` has these models (tests/{label}/models.py); use them, and write django.test.TestCase classes:\n<models>\n{models[:12000]}\n</models>\n"
        style = " (methods named test_... inside django.test TestCase classes)"
    msg = PROMPT.format(repo=inst["repo"], issue=inst["problem_statement"][:8000], patch=inst["patch"][:12000],
                        test_patch=inst["test_patch"][:12000], extra=extra, path=path, cmd=cmd, style=style)
    r = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": msg}], max_completion_tokens=12000)
    text = r.choices[0].message.content or ""
    m = re.search(r"```python\n(.*?)```", text, re.S)
    code = m.group(1) if m else ""
    d = OUT / tid; d.mkdir(exist_ok=True)
    (d / "test_agentlens_diff.py").write_text(code)
    json.dump({"task": tid, "path": path, "command": cmd, "chars": len(code)}, open(d / "plan.json", "w"))
    return tid, len(code)

if __name__ == "__main__":
    ds = dataset()
    todo = [(t, ds[t]) for t in sorted(ds) if not (OUT / t / "plan.json").exists()]
    with cf.ThreadPoolExecutor(8) as ex:
        for tid, n in ex.map(generate, todo):
            print(f"{tid}: {n} chars", flush=True)
    print("GEN-DONE")
