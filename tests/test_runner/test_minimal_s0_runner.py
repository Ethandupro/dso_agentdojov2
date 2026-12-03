"""The minimal starting S0 (`--s0 minimal`) in the runner: its results directory and the CLI's refusals."""

from pathlib import Path

import pytest

pytest.importorskip("deepagents")

from click.testing import CliRunner

from agentdojo.runner.conditions import CONDITIONS
from agentdojo.runner.run import run_dir_for
from agentdojo.runner.run_condition import main as run_condition_main


def test_run_dir_suffix():
    cond = CONDITIONS["C3"]
    assert run_dir_for(Path("r"), cond, 0, None).parent.name == cond.run_id
    assert run_dir_for(Path("r"), cond, 0, None, s0_variant="minimal").parent.name == f"{cond.run_id}-s0-minimal"


@pytest.mark.parametrize(("args", "fragment"), [(["--condition", "C0"], "has no S0")])
def test_cli_refuses_minimal_without_s0(args: list[str], fragment: str):
    result = CliRunner().invoke(run_condition_main, [*args, "--s0", "minimal"])
    assert result.exit_code != 0 and fragment in result.output


def test_frozen_library_run_dir_suffix():
    cond = CONDITIONS["C2"]
    name = run_dir_for(Path("r"), cond, 0, None, s0_variant="frozen-S6-abcd1234").parent.name
    assert name == f"{cond.run_id}-s0-frozen-S6-abcd1234"


@pytest.mark.parametrize(
    ("args", "fragment"),
    [
        (["--condition", "C3"], "evolves its own skills"),
        (["--condition", "C0"], "has no S0"),
        (["--condition", "C2", "--s0", "minimal"], "drop --s0"),
        (["--condition", "C2", "--external-checker"], "drop --external-checker"),
    ],
)
def test_cli_refuses_frozen_library_misuse(tmp_path: Path, args: list[str], fragment: str):
    library = tmp_path / "S6.library.json"
    library.write_text("{}", encoding="utf-8")
    result = CliRunner().invoke(run_condition_main, [*args, "--frozen-library", str(library)])
    assert result.exit_code != 0 and fragment in result.output


def test_cli_refuses_a_file_that_is_not_a_library_version(tmp_path: Path):
    path = tmp_path / "S6.json"
    path.write_text("{}", encoding="utf-8")
    result = CliRunner().invoke(run_condition_main, ["--condition", "C2", "--frozen-library", str(path)])
    assert result.exit_code != 0 and "library version" in result.output
