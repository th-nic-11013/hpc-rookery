#!/usr/bin/env python3
"""Keep rookery's copies of yagura's and hyogo's files in step with them.

yagura and hyogo are their own repositories (split 2026-11-13). Rookery
keeps three kinds of copy, refreshed from their checkouts next to this one
(or $YAGURA_ROOT / $HYOGO_ROOT):

- tool manifests: tests/fixtures/tool_manifests/<repo>.json, a copy of each
  repo's tool_manifest.json (its scripts/tool_manifest.py writes it). The
  code-pack check reads them to know which tools and arguments exist.
- skill scripts: yagura modules the structure-making skill ships as
  standalone scripts (codes/common/structure-making/scripts/), and hyogo's
  MACE scorer (codes/mace/eval/scripts/predict.py).
- the MCP shim: hpc_agent_core/mcp_server.py, yagura/mcp_server.py and
  hyogo/mcp_server.py are deliberate copies from `import sys` on. Never
  synced, only compared: change all three together.

    python3 scripts/sibling_sync.py           # copy the manifests and scripts in
    python3 scripts/sibling_sync.py --check   # exit 1 if any copy differs

Copies come from each sibling's trunk (origin/main, else main; $<REPO>_REF
names another ref), never from whatever branch its checkout is on, so a
sibling sitting on a feature branch is not reported as drift. --worktree
reads the checkout's files instead (to test a sibling branch before it
merges). A sibling that is not checked out is reported and skipped (CI has
none); one that is not a git repository is read from its files.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (rookery path, repo, path in that repo)
COPIES = [
    ("tests/fixtures/tool_manifests/yagura.json", "yagura", "tool_manifest.json"),
    ("tests/fixtures/tool_manifests/hyogo.json", "hyogo", "tool_manifest.json"),
    ("codes/common/structure-making/scripts/geomcheck.py", "yagura", "yagura/geomcheck.py"),
    ("codes/common/structure-making/scripts/inspect_cif.py", "yagura", "yagura/inspect_cif.py"),
    ("codes/common/structure-making/scripts/to_extxyz.py", "yagura", "yagura/to_extxyz.py"),
    ("codes/common/structure-making/scripts/trajectory.py", "yagura", "yagura/analysis/trajectory.py"),
    # the MACE scorer: hyogo's mace_make_finetune ships it in every run folder (eval/predict.py), the
    # mace-eval skill uploads this copy (kairo live-mace-1 gap 5)
    ("codes/mace/eval/scripts/predict.py", "hyogo", "hyogo/mace/predict.py"),
    # the metatomic export: hyogo's mace_make_finetune ships them in every run folder (export/), the
    # lammps-mlmd skill's hand recipe uses these copies (VL-2)
    ("codes/lammps/mlmd/scripts/select_head_cpu.py", "hyogo", "hyogo/mace/export/select_head_cpu.py"),
    ("codes/lammps/mlmd/scripts/check_export.py", "hyogo", "hyogo/mace/export/check_export.py"),
]
SHIMS = {"yagura": "yagura/mcp_server.py", "hyogo": "hyogo/mcp_server.py"}


def sibling(repo: str) -> Path | None:
    env = os.environ.get(f"{repo.upper()}_ROOT")
    path = Path(env) if env else ROOT.parent / repo
    return path if path.is_dir() else None


def trunk(root: Path, repo: str) -> str | None:
    """The ref to read: $<REPO>_REF, else origin/main, else main; None if root is not a repo."""
    refs = [os.environ[f"{repo.upper()}_REF"]] if os.environ.get(f"{repo.upper()}_REF") else ["origin/main", "main"]
    for ref in refs:
        if subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", "-q", f"{ref}^{{commit}}"],
                          capture_output=True).returncode == 0:
            return ref
    return None


def read(root: Path, repo: str, path: str, worktree: bool) -> bytes:
    ref = None if worktree else trunk(root, repo)
    if ref is None:
        return (root / path).read_bytes()
    return subprocess.run(["git", "-C", str(root), "show", f"{ref}:{path}"],
                          capture_output=True, check=True).stdout


def shim_body(text: str) -> str:
    return text[text.index("\nimport sys"):]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if any copy differs")
    ap.add_argument("--worktree", action="store_true",
                    help="read the siblings' checked-out files, not their trunk")
    a = ap.parse_args()
    missing = sorted({repo for _, repo, _ in COPIES if sibling(repo) is None})
    for repo in missing:
        print(f"no {repo} checkout next to this one: its copies not compared", file=sys.stderr)
    stale = []
    for mine, repo, theirs in COPIES:
        root = sibling(repo)
        if root is None:
            continue
        src, dst = read(root, repo, theirs, a.worktree), ROOT / mine
        where = "checkout" if a.worktree else (trunk(root, repo) or "checkout")
        if dst.exists() and src == dst.read_bytes():
            continue
        if a.check:
            stale.append(f"{mine} differs from {repo}/{theirs} ({where})")
        else:
            dst.write_bytes(src)
            print(f"updated {mine} from {repo}/{theirs} ({where})")
    ours = shim_body((ROOT / "hpc_agent_core" / "mcp_server.py").read_text())
    for repo, path in SHIMS.items():
        root = sibling(repo)
        if root is not None and shim_body(read(root, repo, path, a.worktree).decode()) != ours:
            stale.append(f"{repo}/{path} differs from hpc_agent_core/mcp_server.py "
                         "(deliberate copies: change all three together)")
    if stale:
        print("\n".join(stale))
        if a.check:
            print("run python3 scripts/sibling_sync.py (the shim is fixed by hand)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
