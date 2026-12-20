"""Decide whether a leaderboard submission pull request merges, and merge it.

leaderboard-merge.yml runs this after every verification run and after every review. A pull request merges
when all of these hold, each read from GitHub's API rather than from anything the pull request produced:

  - it is open, targets the default branch, and only adds files inside one new submission folder;
  - CI verified its current head commit: the latest "Verify leaderboard submission" run for that commit
    succeeded and its report says "verified" for this pull request;
  - a maintainer (write, maintain or admin access; not the author) approved that same commit, and no
    maintainer's latest review asks for changes.

So a maintainer's approval is required, and it is the only step a person takes: CI's checks run before it,
and the merge and the page rebuild follow it. Whichever comes last, the approval or the verification,
triggers the merge. An approval of an earlier commit does not count.

    python leaderboard/merge_gate.py --repo owner/name --pr 12 [--default-branch main] [--dry-run]

Needs gh, logged in with a token that can merge (GH_TOKEN in the workflow). Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

VERIFY_WORKFLOW = "leaderboard-verify.yml"
MAINTAINER = {"admin", "maintain", "write"}
SUBMISSION_FILE = re.compile(r"^leaderboard/submissions/([a-z0-9][a-z0-9._-]{0,63})/(metadata\.json|scores\.csv|README\.md)$")


def gh(*args: str) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def gh_json(path: str):
    return json.loads(gh("api", path))


def gh_items(path: str) -> list[dict]:
    """Every item of a paginated list endpoint, one JSON object per line."""
    return [json.loads(line) for line in gh("api", path, "--paginate", "--jq", ".[] | @json").splitlines() if line.strip()]


# ── The rules (pure functions, unit-tested) ──────────────────────────────

def files_problem(files: list[dict]) -> str | None:
    """None if the pull request only adds files inside one submission folder, else why not."""
    if not files:
        return "it changes no files"
    folders = set()
    for f in files:
        m = SUBMISSION_FILE.match(f.get("filename", ""))
        if f.get("status") != "added" or m is None:
            return f"it does more than add a submission folder ({f.get('status')} {f.get('filename')})"
        folders.add(m.group(1))
    if len(folders) != 1:
        return f"it adds {len(folders)} submission folders; one per pull request"
    return None


def approval_problem(reviews: list[dict], head: str, author: str, permission) -> str | None:
    """None if a maintainer approved the head commit and none asks for changes, else why not.

    reviews: the API's list, oldest first. permission: login -> "admin" / "maintain" / "write" / "read" / ...
    Each reviewer's latest approve-or-request-changes review counts; comments do not change it."""
    latest: dict[str, dict] = {}
    for r in reviews:
        login = (r.get("user") or {}).get("login")
        if login and r.get("state") in ("APPROVED", "CHANGES_REQUESTED", "DISMISSED"):
            latest[login] = r
    maintainers = {login: r for login, r in latest.items() if login != author and permission(login) in MAINTAINER}
    blocking = [login for login, r in maintainers.items() if r["state"] == "CHANGES_REQUESTED"]
    if blocking:
        return f"{blocking[0]} asked for changes"
    if any(r["state"] == "APPROVED" and r.get("commit_id") == head for r in maintainers.values()):
        return None
    if any(r["state"] == "APPROVED" for r in maintainers.values()):
        return "a maintainer approved an earlier commit; the current one needs approving"
    return "waiting for a maintainer's approval"


def verification_problem(runs: list[dict], report: dict | None, pr: int) -> str | None:
    """None if the latest verification run of the head commit succeeded and its report verified this pull request.

    runs: the verify workflow's runs for the head commit (API order, newest first); report: that run's
    report files ({"verdict": ..., "pr_number": ...}), or None if it has none."""
    if not runs:
        return "CI has not checked the current commit yet"
    run = runs[0]
    if run.get("status") != "completed":
        return "CI is still checking the current commit"
    if run.get("conclusion") != "success":
        return "CI's checks failed for the current commit"
    if not report or report.get("verdict") != "verified" or report.get("pr_number") != str(pr):
        return "CI's report for the current commit does not say verified"
    return None


# ── Reading GitHub ───────────────────────────────────────────────────────

def read_report(repo: str, run_id: int) -> dict | None:
    with tempfile.TemporaryDirectory() as tmp:
        try:
            gh("run", "download", str(run_id), "--repo", repo, "--name", "submission-report", "--dir", tmp)
        except subprocess.CalledProcessError:
            return None
        out = {}
        for name in ("verdict", "pr_number", "head_sha"):
            p = Path(tmp) / name
            if p.is_file():
                out[name] = p.read_text(encoding="utf-8").strip()
        return out


def decide(repo: str, pr_number: int, default_branch: str) -> tuple[bool, str, dict]:
    pr = gh_json(f"repos/{repo}/pulls/{pr_number}")
    if pr.get("state") != "open":
        return False, "the pull request is not open", pr
    if pr["base"]["ref"] != default_branch:
        return False, f"the pull request targets {pr['base']['ref']}, not {default_branch}", pr
    head = pr["head"]["sha"]
    files = gh_items(f"repos/{repo}/pulls/{pr_number}/files")
    if (why := files_problem(files)):
        return False, why, pr
    runs = gh_json(f"repos/{repo}/actions/workflows/{VERIFY_WORKFLOW}/runs?head_sha={head}&event=pull_request&per_page=20")
    runs = sorted(runs.get("workflow_runs", []), key=lambda r: r["created_at"], reverse=True)
    report = read_report(repo, runs[0]["id"]) if runs and runs[0].get("conclusion") == "success" else None
    if (why := verification_problem(runs, report, pr_number)):
        return False, why, pr
    if report.get("head_sha") and report["head_sha"] != head:
        return False, "CI's report is for another commit", pr
    reviews = gh_items(f"repos/{repo}/pulls/{pr_number}/reviews")
    cache: dict[str, str] = {}

    def permission(login: str) -> str:
        if login not in cache:
            try:
                cache[login] = gh_json(f"repos/{repo}/collaborators/{login}/permission").get("permission", "none")
            except subprocess.CalledProcessError:
                cache[login] = "none"
        return cache[login]

    if (why := approval_problem(reviews, head, pr["user"]["login"], permission)):
        return False, why, pr
    return True, "verified by CI and approved by a maintainer", pr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--pr", type=int, required=True)
    ap.add_argument("--default-branch", default="main")
    ap.add_argument("--dry-run", action="store_true", help="decide and print, but do not merge")
    args = ap.parse_args()
    ok, why, pr = decide(args.repo, args.pr, args.default_branch)
    print(f"#{args.pr}: {'merge' if ok else 'not merging'}: {why}")
    if not ok or args.dry_run:
        return
    head = pr["head"]["sha"]
    gh("pr", "merge", str(args.pr), "--repo", args.repo, "--squash", "--match-head-commit", head)
    gh("pr", "comment", str(args.pr), "--repo", args.repo, "--body",
       "Verified by CI and approved by a maintainer, so merged. The leaderboard page is being rebuilt.")
    try:   # a merge made with the workflow's token does not trigger pages.yml by itself
        gh("workflow", "run", "pages.yml", "--repo", args.repo, "--ref", args.default_branch)
    except subprocess.CalledProcessError as e:
        print(f"Could not start the page rebuild: {e.stderr}", file=sys.stderr)


if __name__ == "__main__":
    main()
