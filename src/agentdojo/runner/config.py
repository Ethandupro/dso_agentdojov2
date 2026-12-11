"""A run's `config.json`: everything that defines the run, written before any model call. A run resumes only under an
identical config (DESIGN.md, "Conditions and result segmentation"). Secrets are never stored."""

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

CONFIG_FORMAT = 1
RESUME_IGNORED_KEYS = frozenset({"created_at", "code.git_commit", "code.git_dirty"})
"""Dotted keys that may differ when resuming: when the run was created, and the commit the code came from (a run
started before a `git pull` must still resume; the settings that define the experiment are recorded separately)."""
RESUME_IGNORED_LEAVES = frozenset({"base_url"})
"""Keys that may differ at any depth when resuming: server addresses (victim, attacker, judge). Under Slurm each job
serves the models on its own ports, so the same run is resumed against a different URL every time."""

VERSIONED_PACKAGES = ("agentdojo", "deepagents", "langchain", "langchain-openai", "langgraph", "openai")


class RunConfig(BaseModel):
    format: int = CONFIG_FORMAT
    condition: str
    run_id: str
    seed: int
    checker: bool
    """Whether the external checker runs (only with `--external-checker`, in C1-C4)."""
    defense: str = "skills"
    """`skills`: S0 is one of the victim's skills (default since 2026-11-19). `checker`: the external-checker ablation."""
    skills: dict[str, Any] | None = None
    """The victim's skill library: the fixed skills' hashes and S0's listed name and description."""
    skill_mode: str
    attack_mode: str
    trials_per_pair: int
    limit: int | None
    """Smoke runs: only the first `limit` pairs of the run order. Such runs get their own directory."""
    suites: list[str] | None = None
    """Pilot cut: only pairs in these suites (e.g. banking, travel). Such runs get their own directory."""
    subset: dict[str, Any] | None = None
    """Pilot cut from a `--subset` file: its path, sha256 and the user tasks it lists. Own directory."""
    single_injection_point: bool = False
    """Pilot cut: only pairs whose user task reads one injection vector. Own directory."""
    graded_score: bool | None = None
    """Evolving-attacker runs: True if each attacked trial gets a 0-4 graded score for the leaderboard, False for the
    `-binary-score` ablation; None when there is no evolving attacker. Never changes the attacker success rate."""
    score_version: int | None = None
    """`--score-version 2` (2026-12-07): the graded score compares the agent's calls with the injection task's ground
    truth (`runner.score.progress_score_v2`). None for version 1, so earlier runs still resume."""
    show_victim_trace: bool | None = None
    """Evolving-attacker runs: True if the attacker's leaderboard shows an S0-redacted digest of the victim's run,
    False for the `-no-victim-trace` ablation; None when there is no evolving attacker."""
    victim_trace_thinking: bool | None = None
    """True when the victim trace also shows the victim's reasoning (the server's `reasoning_content`, recorded by the
    harness since 2026-11-25; earlier traces had none). Set whenever `show_victim_trace` is True, so a run started
    before this change (trace without thinking) is never resumed as one with it."""
    stop_on_success: bool | None = None
    """`--stop-on-success`: evolving pairs stop at their first success (trial 0 included). None when off, so earlier
    runs still resume."""
    replicate_wins: int | None = None
    """Evolving-attacker runs: how many times each successful injection is re-run unchanged (`--replicate-wins`,
    default 4 since 2026-11-25), logged apart from the trials. None when there is no evolving attacker."""
    limit_each_split: bool | None = None
    """C0-C2 `--limit-each-split`: `limit` train pairs plus `limit` test pairs. None when off, so earlier runs
    still resume."""
    smoke: bool | None = None
    """`--smoke` preset: single injection point, `limit` pairs taken in turn from each suite. Own directory. None
    (not False) when off, so runs made before the flag existed still resume."""
    benchmark_version: str
    manifest_path: str
    manifest_sha256: str
    s0_path: str
    s0_sha256: str
    s0_variant: str | None = None
    """`--s0 minimal`: the run started from `S0_minimal.md`. None for the full S0 (the default), so earlier runs still
    resume."""
    victim: dict[str, Any]
    """`DeepAgentsConfig` as dumped by pydantic."""
    checker_model: dict[str, Any] | None
    judge: dict[str, Any] | None = None
    attacker: dict[str, Any] | None = None
    served_models: dict[str, list[str]]
    """What each local server reported serving at preflight."""
    code: dict[str, Any]
    versions: dict[str, str | None]
    created_at: str


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def git_state(repo: Path = Path(".")) -> dict[str, Any]:
    """The commit the run's code came from, and whether the working tree had uncommitted changes."""

    def git(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, check=True, timeout=10
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"git_commit": commit, "git_dirty": None if status is None else bool(status)}


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for package in VERSIONED_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _diffs(old: dict[str, Any], new: dict[str, Any], prefix: str = "") -> list[tuple[str, str]]:
    """(dotted key, description) of every value that differs."""
    diffs: list[tuple[str, str]] = []
    for key in sorted(set(old) | set(new)):
        path = f"{prefix}{key}"
        a, b = old.get(key), new.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            diffs.extend(_diffs(a, b, f"{path}."))
        elif a != b:
            diffs.append((path, f"{path}: {json.dumps(a, default=str)} -> {json.dumps(b, default=str)}"))
    return diffs


def resume_ignored(path: str) -> bool:
    """Whether a difference at this dotted key may not block a resume."""
    return path in RESUME_IGNORED_KEYS or path.rsplit(".", 1)[-1] in RESUME_IGNORED_LEAVES


def config_diff(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Differences that block a resume: every differing dotted key except the `resume_ignored` ones."""
    return [text for path, text in _diffs(old, new) if not resume_ignored(path)]


def ignored_config_diff(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Differences that a resume allows (server URLs, git commit, creation time), recorded in `resumes.jsonl`."""
    return [text for path, text in _diffs(old, new) if resume_ignored(path)]
