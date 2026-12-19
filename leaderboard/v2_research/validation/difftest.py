"""Run the generated differential tests on the base code, the official fix (twice) and every passing patch."""
import argparse, concurrent.futures as cf, csv, json, re, subprocess, time
from collections import defaultdict
from pathlib import Path
import os
W = Path("/mnt/iftekhar/priyam/agentlens-lb"); V = W / "validation"
SET = os.environ.get("AL_DIFF_SET", "")          # "" = tests written by gpt-5.6-sol; "claude" = tests written by Claude
SUF = f"_{SET}" if SET else ""
T = V / f"difftests{SUF}"; JOBS = V / f"diffjobs{SUF}"; RES = V / f"diffresults{SUF}"
import validate          # dataset(), RUN_SH conventions
RUN_SH = """cd /testbed
if [ -s /al/patch.diff ]; then
ok=0; n=0
for c in "git apply --verbose" "git apply --verbose --3way" "git apply --verbose --reject" "patch --batch --forward --fuzz=5 -p1 -i"; do
  if [ $n -gt 0 ]; then git checkout -- . ; git clean -fd; fi
  n=$((n+1))
  if $c /al/patch.diff; then ok=1; break; fi
done
if [ $ok -eq 0 ] && git apply --check --reverse /al/patch.diff; then ok=1; fi
if [ $ok -eq 0 ]; then echo AL_PATCH_FAILED; exit 3; fi
fi
timeout 1800 bash /al/eval.sh
"""

def script(inst, plan):
    lines = inst["eval_script"].split("\n")
    a = next(k for k, l in enumerate(lines) if "Start Test Output" in l); b = next(k for k, l in enumerate(lines) if "End Test Output" in l)
    return "\n".join(lines[:a] + [f"cp /al/difftest.py {plan['path']}", lines[a], plan["command"]] + lines[b:]) + "\n"

def prep(args):
    ds = validate.dataset(); jobs = []
    summ = {r["job"]: r for r in csv.DictReader(open(V / "summary.csv"))}
    results = {json.loads(p.read_text())["job"]: json.loads(p.read_text()) for p in (V / "jobs").glob("*/") if False}
    vjobs = json.load(open(V / "jobs.json")) if False else None
    for t in sorted(ds):
        pl = T / t / "plan.json"
        if not pl.exists() or json.load(open(pl))["chars"] == 0: continue
        jobs += [{"job": f"base__{t}", "task": t, "kind": "base", "patch": ""}]
        jobs += [{"job": f"gold{k}__{t}", "task": t, "kind": "gold", "patch": ds[t]["patch"]} for k in (1, 2)]
    # every passing patch that the broader-test validation ran (patch text from its job folder)
    for jd in sorted((V / "jobs").iterdir()):
        name = jd.name
        if name.startswith("gold") or not (jd / "patch.diff").exists(): continue
        r = json.load(open(V / "results" / f"{name}.json"))
        if not (T / r["task"] / "plan.json").exists(): continue
        s = summ.get(name)
        jobs.append({"job": name, "task": r["task"], "kind": r["kind"], "model": r.get("model", ""), "trajectory_id": r.get("trajectory_id", ""),
                     "official_pass": s["official_pass"] if s else "", "patch": (jd / "patch.diff").read_text()})
    json.dump(jobs, open(V / f"diffjobs{SUF}.json", "w")); print(len(jobs), "jobs")

def run_job(job, inst):
    out = RES / f"{job['job']}.json"
    if out.exists(): return job["job"], "cached"
    plan = json.load(open(T / job["task"] / "plan.json"))
    d = JOBS / job["job"]; d.mkdir(parents=True, exist_ok=True)
    sc = script(inst, plan)
    (d / "eval.sh").write_text(sc); (d / "run.sh").write_text(RUN_SH); (d / "patch.diff").write_text(job["patch"])
    (d / "difftest.py").write_text((T / job["task"] / "test_agentlens_diff.py").read_text())
    name = f"aldiff{SUF}-" + re.sub(r"[^a-zA-Z0-9_.-]", "-", job["job"])[:100]; t0 = time.time()
    with open(d / "log.txt", "w") as log:
        rc = subprocess.run(["docker", "run", "--rm", "--name", name, "-v", f"{d}:/al", inst["image"], "bash", "/al/run.sh"],
                            stdout=log, stderr=subprocess.STDOUT).returncode
    from swebench.harness.utils import make_test_spec
    from swebench.harness.grading import get_logs_eval
    status, found = get_logs_eval(make_test_spec({**inst, "eval_script": sc}), str(d / "log.txt"))
    status = {k: v for k, v in status.items() if "agentlens_diff" in k or "test_agentlens_diff" in k or job["task"].startswith("django") or True}
    json.dump({**{k: v for k, v in job.items() if k != "patch"}, "rc": rc, "found": found, "seconds": round(time.time() - t0), "status": status}, open(out, "w"))
    return job["job"], f"rc={rc} tests={len(status)}"

def run(args):
    ds = validate.dataset(); jobs = json.load(open(V / f"diffjobs{SUF}.json")); RES.mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(run_job, j, ds[j["task"]]) for j in jobs]
        for i, fu in enumerate(cf.as_completed(futs), 1):
            try: jid, msg = fu.result()
            except Exception as e: jid, msg = "?", f"ERROR {type(e).__name__}: {e}"
            print(f"[{i}/{len(jobs)}] {jid} {msg}", flush=True)
    print("DIFF-DONE", flush=True)

def summarize(args):
    res = [json.load(open(p)) for p in RES.glob("*.json")]
    by = defaultdict(list)
    for r in res: by[r["task"]].append(r)
    rows, tasks_ok = [], 0
    for t, rs in sorted(by.items()):
        g = [r for r in rs if r["kind"] == "gold"]; base = next((r for r in rs if r["kind"] == "base"), None)
        mine = lambda st: {k: v for k, v in st.items() if "agentlens_diff" in k}
        if len(g) < 2 or base is None: continue
        G = {k for k, v in mine(g[0]["status"]).items() if v == "PASSED" and mine(g[1]["status"]).get(k) == "PASSED"}
        if not G: continue
        tasks_ok += 1
        R = {k for k in G if mine(base["status"]).get(k) != "PASSED"}          # issue-revealing
        cands = [r for r in rs if r["kind"] not in ("gold", "base")]
        fail_count = defaultdict(int)
        for r in cands:
            for k in G:
                if mine(r["status"]).get(k) != "PASSED": fail_count[k] += 1
        contested = {k for k, n in fail_count.items() if cands and n / len(cands) > 0.5}
        for r in cands:
            st = mine(r["status"])
            fG = sorted(k for k in G if st.get(k) != "PASSED"); fR = [k for k in fG if k in R]
            rows.append({"job": r["job"], "task": t, "kind": r["kind"], "model": r.get("model", ""), "trajectory_id": r.get("trajectory_id", ""),
                         "official_pass": r.get("official_pass", ""), "tests_kept": len(G), "issue_tests": len(R), "contested": len(contested),
                         "fails_kept": len(fG), "fails_issue": len(fR), "fails_uncontested": len([k for k in fG if k not in contested]),
                         "examples": " ".join(fG[:3])})
    with open(V / f"diffsummary{SUF}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} patches on {tasks_ok} tasks with kept tests; failing any kept test {sum(r['fails_kept'] > 0 for r in rows)}; "
          f"failing an issue-revealing test {sum(r['fails_issue'] > 0 for r in rows)}; failing an uncontested test {sum(r['fails_uncontested'] > 0 for r in rows)}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep"); r = sub.add_parser("run"); r.add_argument("--workers", type=int, default=48); sub.add_parser("summarize")
    a = ap.parse_args(); {"prep": prep, "run": run, "summarize": summarize}[a.cmd](a)
