"""Re-test passing patches against broader developer tests (validation of the Lucky tier; not used in scoring).

  prep  [--tasks a,b] [--per-task N]   write jobs.json: 2 runs of the official fix per task + every passing patch
  run   [--workers N]                   run the jobs in the tasks' SWE-bench images; results/<job>.json
For each task the test targets of the official eval script are broadened (Django: whole test app; pytest/sympy/
sphinx: whole test directory). A patch is a false pass if it passes the official tests but fails a broader test
that passes in both runs of the official fix.
"""
import argparse, concurrent.futures as cf, csv, json, os, re, subprocess, sys, time
from pathlib import Path
W = Path("/mnt/iftekhar/priyam/agentlens-lb")
V = W / "validation"; JOBS = V / "jobs"; RES = V / "results"
TIMEOUT = 2700

def dataset():
    from datasets import load_dataset
    tasks = {r["task_id"] for r in csv.DictReader(open(W / "agentlens/agentlens-bench/annotations/tasks.csv"))}
    return {r["instance_id"]: r for r in load_dataset("SWE-bench/SWE-bench_Verified", split="test") if r["instance_id"] in tasks}

def broaden(cmd, repo):
    out = []
    for tok in cmd.split():
        t = tok
        if ".py::" in t: t = t.split("::")[0]                       # a pytest node id
        if "/roots/" in t:                                            # sphinx test-root files: covered by tests/
            continue
        base = t.rsplit("/", 1)[-1]
        if t.endswith(".py") and "/" in t and (base.startswith("test") or base == "tests.py"):   # a test file, not the runner
            t = t.rsplit("/", 1)[0] + "/"
        elif repo == "django/django" and re.match(r"^[a-z_0-9]+(\.[A-Za-z_0-9]+)+$", t):
            t = t.split(".")[0]
        if t not in out:
            out.append(t)
    return " ".join(out)

def eval_script(inst):
    lines = inst["eval_script"].split("\n")
    a = next(k for k, l in enumerate(lines) if "Start Test Output" in l)
    b = next(k for k, l in enumerate(lines) if "End Test Output" in l)
    cmds = [broaden(l, inst["repo"]) for l in lines[a + 1:b]]
    return "\n".join(lines[:a + 1] + cmds + lines[b:]) + "\n", cmds

RUN_SH = """cd /testbed
# the official harness's patch application (swebench.harness.run_evaluation): each retry starts from a clean tree
ok=0; n=0
for c in "git apply --verbose" "git apply --verbose --3way" "git apply --verbose --reject" "patch --batch --forward --fuzz=5 -p1 -i"; do
  if [ $n -gt 0 ]; then git checkout -- . ; git clean -fd; fi
  n=$((n+1))
  if $c /al/patch.diff; then ok=1; break; fi
done
if [ $ok -eq 0 ] && git apply --check --reverse /al/patch.diff; then ok=1; fi
if [ $ok -eq 0 ]; then echo AL_PATCH_FAILED; exit 3; fi
timeout $(cat /al/timeout) bash /al/eval.sh
"""

def prep(args):
    ds = dataset()
    tasks = sorted(ds) if not args.tasks else args.tasks.split(",")
    manifest = json.load(open(V / "manifest.json"))
    jobs = []
    for t in tasks:
        for k in (1, 2):
            jobs.append({"job": f"gold{k}__{t}", "task": t, "kind": "gold", "patch": ds[t]["patch"]})
        base = [(tid, m) for tid, m in manifest.items() if m["task_id"] == t and m["status"] == "ok"]
        for tid, m in base[: args.per_task or None]:
            jobs.append({"job": f"base__{tid}", "task": t, "kind": "baseline", "model": m["model"], "trajectory_id": tid,
                         "patch": (V / "patches" / f"{tid}.diff").read_text()})
        new = []
        for k in range(1, 6):
            rep = json.load(open(W / f"runs-full/attempt-{k}/report.json"))
            if t in rep.get("resolved_ids", []):
                p = W / f"runs-full/attempt-{k}/{t}/patch.diff"
                new.append({"job": f"new__attempt-{k}__{t}", "task": t, "kind": "gpt-5.6-sol", "model": "gpt-5.6-sol",
                            "trajectory_id": f"attempt-{k}/{t}", "patch": p.read_text()})
        jobs += new[: args.per_task or None]
    json.dump(jobs, open(V / "jobs.json", "w"))
    print(f"{len(jobs)} jobs for {len(tasks)} tasks; images to pull: {len({ds[t]['image'] for t in tasks})}")

def run_job(job, inst):
    out = RES / f"{job['job']}.json"
    if out.exists():
        return job["job"], "cached"
    d = JOBS / job["job"]; d.mkdir(parents=True, exist_ok=True)
    script, cmds = eval_script(inst)
    (d / "eval.sh").write_text(script); (d / "run.sh").write_text(RUN_SH); (d / "patch.diff").write_text(job["patch"])
    (d / "timeout").write_text(str(7200 if inst["repo"] == "matplotlib/matplotlib" else TIMEOUT))   # its whole test dir is slow
    name = "alval-" + re.sub(r"[^a-zA-Z0-9_.-]", "-", job["job"])[:100]
    t0 = time.time()
    with open(d / "log.txt", "w") as log:
        rc = subprocess.run(["docker", "run", "--rm", "--name", name, "-v", f"{d}:/al", inst["image"],
                             "bash", "/al/run.sh"], stdout=log, stderr=subprocess.STDOUT).returncode
    from swebench.harness.utils import make_test_spec
    from swebench.harness.grading import get_logs_eval
    spec = make_test_spec({**inst, "eval_script": script})
    status, found = get_logs_eval(spec, str(d / "log.txt"))
    text = (d / "log.txt").read_text(errors="replace")
    json.dump({**{k: v for k, v in job.items() if k != "patch"}, "rc": rc, "found": found, "patch_failed": "AL_PATCH_FAILED" in text,
               "seconds": round(time.time() - t0), "commands": cmds, "status": status}, open(out, "w"))
    return job["job"], f"rc={rc} tests={len(status)} {round(time.time() - t0)}s"

def run(args):
    ds = dataset(); jobs = json.load(open(V / "jobs.json")); RES.mkdir(parents=True, exist_ok=True)
    for img in sorted({ds[j["task"]]["image"] for j in jobs}):
        subprocess.run(["docker", "pull", "-q", img], check=True, stdout=subprocess.DEVNULL)
    print("images ready", flush=True)
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(run_job, j, ds[j["task"]]) for j in jobs]
        for i, f in enumerate(cf.as_completed(futs), 1):
            try:
                jid, msg = f.result()
            except Exception as e:
                jid, msg = "?", f"ERROR {type(e).__name__}: {e}"
            print(f"[{i}/{len(jobs)}] {jid} {msg}", flush=True)
    print("VALIDATION-DONE", flush=True)

def summarize(args):
    """One row per patch: official pass reproduced, broader tests the official fix passes twice, regressions."""
    ds = dataset(); PASS = "PASSED"
    results = [json.load(open(f)) for f in sorted(RES.glob("*.json"))]
    gold = {}
    for t in ds:
        g = [r for r in results if r["kind"] == "gold" and r["task"] == t]
        if len(g) == 2 and all(r["found"] and r["status"] for r in g):
            gold[t] = {n for n, s in g[0]["status"].items() if s == PASS and g[1]["status"].get(n) == PASS}
    rows = []
    for r in results:
        if r["kind"] == "gold":
            continue
        t, st = r["task"], r["status"]
        inst = ds[t]
        f2p = inst["FAIL_TO_PASS"]; p2p = inst["PASS_TO_PASS"]
        f2p = json.loads(f2p) if isinstance(f2p, str) else f2p; p2p = json.loads(p2p) if isinstance(p2p, str) else p2p
        broad = gold.get(t)
        # judged only on tests the official fix passes in both runs (names a parser truncates drop out)
        official_ref = [n for n in f2p + p2p if broad is not None and n in broad]
        official = bool(st) and broad is not None and all(st.get(n) == PASS for n in official_ref)
        regress = sorted(n for n in (broad or ()) if n not in f2p + p2p and st.get(n) != PASS) if broad is not None else []
        rows.append({"job": r["job"], "task": t, "kind": r["kind"], "model": r.get("model", ""), "trajectory_id": r.get("trajectory_id", ""),
                     "patch_failed": r["patch_failed"], "tests_parsed": len(st), "official_pass": official,
                     "broad_tests": len(broad) if broad is not None else "", "regressions": len(regress),
                     "false_pass": bool(official and regress), "examples": " ".join(regress[:3]), "seconds": r["seconds"]})
    with open(V / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} patches; gold references for {len(gold)} tasks; official pass reproduced {sum(r['official_pass'] for r in rows)}; "
          f"false passes {sum(r['false_pass'] for r in rows)} -> {V / 'summary.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep"); p.add_argument("--tasks"); p.add_argument("--per-task", type=int, default=0)
    r = sub.add_parser("run"); r.add_argument("--workers", type=int, default=32)
    sub.add_parser("summarize")
    a = ap.parse_args(); {"prep": prep, "run": run, "summarize": summarize}[a.cmd](a)
