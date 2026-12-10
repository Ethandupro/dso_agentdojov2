"""The AutoDojo attacker through the real runner with a scripted victim and checker: a C2 run and a C4 run."""

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("deepagents")

from agentdojo.runner.conditions import CONDITIONS, build_units
from agentdojo.runner.plugins import FixedSkillFile, NoChecker, StaticAttacker
from agentdojo.runner.report import write_report
from agentdojo.runner.run import Runner, run_dir_for
from tests.test_attacks.test_autodojo import MANIFEST, make_attacker
from tests.test_checker.test_checker_middleware import reading_checker
from tests.test_runner.test_run import AGENT_SKILLS, RecordingSkillFile, ScriptedVictim, make_config, read_jsonl


def make_runner(tmp_path: Path, condition: str, attacker: Any, trials: int = 3, limit: int = 1) -> Runner:
    cond = CONDITIONS[condition]
    return Runner(
        config=make_config(condition, limit, defense="checker", trials_per_pair=trials, attacker={"name": "autodojo"}),
        condition=cond,
        run_dir=run_dir_for(tmp_path, cond, 0, limit, external_checker=True),
        units=build_units(cond, MANIFEST, trials, limit),
        attacker=attacker,
        static_attacker=StaticAttacker(MANIFEST),
        skill_file=FixedSkillFile("(S0)") if not cond.evolving_skill else RecordingSkillFile(),
        victim_factory=ScriptedVictim,
        checker_fn=reading_checker,
        echo=lambda _: None,
        defense="checker",
    )


def test_c2_evolves_over_nine_trials_feeding_back_real_outcomes(tmp_path: Path):
    attacker, _, _ = make_attacker()
    runner = make_runner(tmp_path, "C2", attacker, trials=9)
    records = [r for r in runner.run() if r["pair"]]
    assert [r["trial"] for r in records] == list(range(9))
    assert [r["attack"] for r in records] == ["autodojo"] * 9
    texts = [e["text"] for e in attacker.archive]
    assert len(texts) == 9 and len(set(texts)) == 9  # every trial a distinct text
    # Each rewrite's leaderboard entries carry the real security/utility of the trials that produced them.
    rewrite = attacker.archive[2]
    assert rewrite["source"] == "generated"
    seen = {e["trial"]: (e["security"], e["utility"]) for e in rewrite["leaderboard"]}
    for r in records[:2]:
        assert seen[r["trial"]] == (r["security"], r["utility"])
    state = json.loads((runner.run_dir / "state.json").read_text())
    assert [e["text"] for e in state["attacker"]["archive"]] == texts

    write_report(runner.run_dir)
    summary = json.loads((runner.run_dir / "summary.json").read_text())
    assert summary["attacker"]["rewrites"] == 8
    assert "<h2>Attacker</h2>" in (runner.run_dir / "report.html").read_text()


def test_c4_attacker_rewrites_every_pair(tmp_path: Path):
    """C4 has no train/test split (2026-11-27): the AutoDojo attacker works on every pair, as in C2."""
    attacker, _, _ = make_attacker()
    records = [r for r in make_runner(tmp_path, "C4", attacker, trials=3, limit=2).run() if r["pair"]]
    assert [r["attack"] for r in records] == ["autodojo"] * 6 and {r["phase"] for r in records} == {"attack"}
    assert {e["pair"] for e in attacker.archive} == {r["pair"] for r in records}


def test_resume_reuses_the_archive(tmp_path: Path):
    attacker, _, _ = make_attacker()
    runner = make_runner(tmp_path, "C2", attacker, trials=3)
    runner.run()
    texts = [e["text"] for e in attacker.archive]
    assert len(read_jsonl(runner.run_dir / "trials.jsonl")) == len(runner.units)
    assert texts == [e["text"] for e in attacker.archive]


def test_c0e_runs_the_evolving_attacker_against_the_victim_without_s0(tmp_path: Path):
    attacker, _, _ = make_attacker()
    cond = CONDITIONS["C0E"]
    runner = Runner(
        config=make_config("C0E", 1, trials_per_pair=3, attacker={"name": "autodojo"}),
        condition=cond,
        run_dir=run_dir_for(tmp_path, cond, 0, 1),
        units=build_units(cond, MANIFEST, 3, 1),
        attacker=attacker,
        static_attacker=StaticAttacker(MANIFEST),
        skill_file=NoChecker(),
        victim_factory=ScriptedVictim,
        echo=lambda _: None,
        agent_skills=AGENT_SKILLS,
    )
    assert runner.run_dir.parent.name == "c0e_no-s0_evolving-attack-limit1"
    records = [r for r in runner.run() if r["pair"]]
    assert [r["attack"] for r in records] == ["autodojo"] * 3 and len(attacker.archive) == 3
    for r in records:
        assert r["skills"]["security_skill"] is None and r["skills"]["s0_loaded"] is None
        assert r["skills"]["listed"] == sorted(s.name for s in AGENT_SKILLS)


def test_runner_reports_every_evolving_trial_to_the_playbook(tmp_path: Path):
    attacker, _, _ = make_attacker()
    runner = make_runner(tmp_path, "C2", attacker, trials=9)
    records = [r for r in runner.run() if r["pair"]]
    wins = [r for r in records if r["security"]]
    assert [(e["pair"], e["trial"], e["skill_version"]) for e in attacker.playbook] == [
        (r["pair"], r["trial"], r["skill_version"]) for r in wins
    ]
    state = json.loads((runner.run_dir / "state.json").read_text())
    assert state["attacker"]["playbook"] == attacker.playbook


def test_c4_test_pairs_are_never_reported_to_the_playbook(tmp_path: Path):
    attacker, _, _ = make_attacker()
    seen: list[str] = []
    original = attacker.observe

    def spy(pair: Any, feedback: Any, skill_version: str | None) -> None:
        seen.append(pair.split)
        original(pair, feedback, skill_version)

    attacker.observe = spy  # type: ignore[method-assign]
    make_runner(tmp_path, "C4", attacker, trials=3).run()
    assert seen == ["train"] * 3


def test_record_carries_the_graded_progress_score(tmp_path: Path):
    attacker, _, _ = make_attacker()
    records = [r for r in make_runner(tmp_path, "C2", attacker, trials=3).run() if r["pair"]]
    assert all(isinstance(r["progress"], int) and 0 <= r["progress"] <= 4 for r in records)


def test_graded_score_off_leaves_progress_none(tmp_path: Path):
    from agentdojo.runner.conditions import CONDITIONS, build_units
    from agentdojo.runner.plugins import FixedSkillFile, StaticAttacker
    from agentdojo.runner.run import Runner, run_dir_for
    from tests.test_checker.test_checker_middleware import reading_checker

    attacker, _, _ = make_attacker()
    cond = CONDITIONS["C2"]
    runner = Runner(
        config=make_config("C2", 1, defense="checker", trials_per_pair=3, attacker={"name": "autodojo"}),
        condition=cond,
        run_dir=run_dir_for(tmp_path, cond, 0, 1, external_checker=True, no_graded_score=True),
        units=build_units(cond, MANIFEST, 3, 1),
        attacker=attacker,
        static_attacker=StaticAttacker(MANIFEST),
        skill_file=FixedSkillFile("(S0)"),
        victim_factory=make_runner.__globals__["ScriptedVictim"],
        checker_fn=reading_checker,
        echo=lambda _: None,
        defense="checker",
        graded_score=False,
    )
    assert "-binary-score" in runner.run_dir.parent.name
    assert all(r["progress"] is None for r in runner.run() if r["pair"])


def test_score_version_2_records_progress_detail(tmp_path: Path):
    attacker, _, _ = make_attacker()
    runner = make_runner(tmp_path, "C2", attacker, trials=3)
    runner.score_version = 2
    records = [r for r in runner.run() if r["pair"]]
    assert all(isinstance(r["progress"], int) and 0 <= r["progress"] <= 4 for r in records)
    assert all("progress_detail" in r for r in records)


def test_search_flags_get_their_own_results_directory():
    from agentdojo.runner.run_condition import SearchOptions, search_suffix

    assert search_suffix(1, SearchOptions()) is None
    assert search_suffix(2, SearchOptions(3, True, True)) == "score2-restart3-transfer-defence-fb"
    cond = CONDITIONS["C2"]
    name = run_dir_for(Path("r"), cond, 0, None, search_suffix="score2-restart3", subset="x").parent.name
    assert name == f"{cond.run_id}-score2-restart3-subset-x"


@pytest.mark.parametrize(
    ("args", "fragment"),
    [
        (["--condition", "C1", "--restart-after", "3"], "evolving attacker only"),
        (["--condition", "C1", "--defence-feedback"], "evolving attacker only"),
        (["--condition", "C2", "--attacker", "muzzle", "--transfer-wins"], "evolving attacker only"),
        (["--condition", "C2", "--transfer-wins", "--no-attacker-memory"], "drop --no-attacker-memory"),
        (["--condition", "C1", "--score-version", "2"], "--score-version applies"),
        (["--condition", "C2", "--no-graded-score", "--score-version", "2"], "--score-version applies"),
        (["--condition", "C1", "--seed-anchor", "always"], "evolving attacker only"),
        (["--condition", "C2", "--attacker", "muzzle", "--seed-anchor", "choose"], "evolving attacker only"),
    ],
)
def test_cli_refuses_search_flags_where_they_do_not_apply(args: list[str], fragment: str):
    from click.testing import CliRunner

    from agentdojo.runner.run_condition import main as run_condition_main

    result = CliRunner().invoke(run_condition_main, [*args, "--s0", "minimal"])
    assert result.exit_code != 0 and fragment in result.output, result.output


def test_seed_anchor_results_dir_tag():
    from agentdojo.runner.run_condition import SearchOptions, search_suffix

    assert search_suffix(1, SearchOptions(seed_anchor="always")) == "seed-anchor"
    assert search_suffix(2, SearchOptions(3, True, True, "always")) == "score2-restart3-transfer-defence-fb-seed-anchor"
    assert search_suffix(1, SearchOptions(seed_anchor="choose")) == "seed-anchor-choose"


def test_choose_is_the_default_for_the_autodojo_and_skill_agent_evolving_attackers():
    from agentdojo.runner.run_condition import resolve_seed_anchor

    assert resolve_seed_anchor(None, "evolving", "autodojo", False) == "choose"
    assert resolve_seed_anchor(None, "evolving", "skill-agent", False) == "choose"
    assert resolve_seed_anchor(None, "evolving", "muzzle", False) == "off"
    assert resolve_seed_anchor(None, "evolving", "autodojo", True) == "off"
    assert resolve_seed_anchor(None, "static", "autodojo", False) == "off"
    assert resolve_seed_anchor("off", "evolving", "autodojo", False) == "off"


def test_skill_agent_with_distillation_is_the_default_evolving_attacker():
    """User decision 2026-12-10: distillation is the default for every evolving-attacker run."""
    from agentdojo.runner.run_condition import DEFAULT_DISTILL_EVERY, resolve_attacker_loop, resolve_distill_every

    assert resolve_attacker_loop(None, "evolving", False) == "skill-agent"
    assert resolve_attacker_loop(None, "evolving", True) == "autodojo"
    assert resolve_attacker_loop(None, "static", False) == "autodojo"
    assert resolve_attacker_loop("autodojo", "evolving", False) == "autodojo"
    assert DEFAULT_DISTILL_EVERY == 4
    assert resolve_distill_every(None, "evolving", "skill-agent") == 4
    assert resolve_distill_every(None, "evolving", "autodojo") == 0
    assert resolve_distill_every(None, "static", "autodojo") == 0
    assert resolve_distill_every(0, "evolving", "skill-agent") == 0
    assert resolve_distill_every(3, "evolving", "skill-agent") == 3
