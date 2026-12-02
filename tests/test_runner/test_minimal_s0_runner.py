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
