"""One command per run: one condition at one seed, resumable.

    uv run --extra deepagents python -m agentdojo.runner.run_condition --condition C1
    uv run --extra deepagents python -m agentdojo.runner.run_condition --condition C1 --limit 5   # smoke run

Runs on the GPU VM against the local vLLM servers (`local_victim/serve_all.sh`): the victim (Magistral Small 1.2, thinking,
no draft model) on port 8000. Results go to `results/<run_id>/seed_<n>/` (`results/<run_id>-limit<N>/...` for smoke
runs). Run the same command again to resume after a crash or Ctrl-C; it refuses to resume under a different config.

Defence (redesign of 2026-11-19): the victim has a skill library, the fixed skills in
`skillfile_evolution/skill_files/agent_skills/` plus, in C1-C4, the security skill S0 (evolved by the judge in C3/C4).
`--external-checker` runs the earlier design instead (no skills; S0_checker.md read by the Qwen3.5-9B checker on
port 8002) and writes to its own `-external-checker` results directory.

All five conditions run here. C2 and C4 also need the attacker's local vLLM server (started by
`local_victim/serve_all.sh` on GPU 1). C3 and C4 also need the judge's OpenRouter key (`OPENROUTER_API_KEY`,
e.g. from `--env-file ~/api.env`, whose values win over variables already set in the shell); the key is never written
to the run directory.
"""

import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import click
import openai
from dotenv import load_dotenv

from agentdojo import experiment_models
from agentdojo.agent_pipeline.agent_skills import MIDTASK_LOADING, SKILLS_PROMPTS, load_skills_dir
from agentdojo.agent_pipeline.deepagents_pipeline import (
    DeepAgentsConfig,
    DeepAgentsPipeline,
    ToolMiddlewareFactory,
    fetch_hf_text,
)
from agentdojo.attacks.adaptive.autodojo import (
    AutoDojoAttacker,
    AutoDojoSettings,
    SkillAgentAttacker,
    SkillAgentSettings,
)
from agentdojo.attacks.adaptive.muzzle import AttackerModelConfig, MuzzleAttacker, MuzzleSettings
from agentdojo.checker.middleware import CHECKER_REPLY_SCHEMA, CHECKER_USER_TEMPLATE, local_checker_fn
from agentdojo.runner.conditions import CONDITIONS, LEARNING_PHASES, PairFilter, Unit, build_units, load_subset
from agentdojo.runner.config import RunConfig, git_state, now, package_versions, sha256_text
from agentdojo.runner.evolving import EvolvingSkillFile
from agentdojo.runner.manifest import DEFAULT_MANIFEST_PATH, ManifestMismatchError, check_manifest, manifest_sha256
from agentdojo.runner.plugins import (
    Attacker,
    FixedSkillFile,
    FrozenLibrary,
    NoChecker,
    SkillFileSource,
    StaticAttacker,
)
from agentdojo.runner.report import write_report
from agentdojo.runner.run import DEFAULT_REPLICATE_WINS, ConfigMismatchError, Runner, quick_summary, run_dir_for
from agentdojo.skillfile.checks import EditPolicy
from agentdojo.skillfile.judge import (
    BATCH_FOCUS,
    BATCH_FOCUS_GOAL_ONLY,
    BATCH_INTRO,
    DEFAULT_JUDGE_MAX_TOKENS,
    DEFAULT_JUDGE_MODEL,
    GOAL_ONLY_TEXTS,
    JUDGE_SYSTEM_PROMPTS,
    KIND_MATCH_PROMPT,
    LIBRARY_FOCUS,
    LIBRARY_PROMPT,
    QUOTE_WORDS,
    RULE_MATCH_SYSTEM_PROMPT,
    UNTRUSTED_NOTE,
    SkillFileEvolver,
    openrouter_client,
    openrouter_judge_fn,
)
from agentdojo.skillfile.library import INDEX_OPENING, SKILL_LOADINGS, SPECIALIST_WHEN_TEXT, LibraryPolicy
from agentdojo.skillfile.structure import add_rule_sections, load_skill_file
from agentdojo.skillfile.tokens import vllm_token_counter
from agentdojo.skillfile.trigger import TriggerPolicy

JUDGE_KEY_ENV = experiment_models.JUDGE_API_KEY_ENV

AUTODOJO_LOOPS = ("autodojo", "skill-agent")
"""Evolving attacker loops that share AutoDojo's settings (memory, strategy bank, victim trace); 'muzzle' does not."""


class PreflightError(Exception):
    pass


def served_models(base_url: str, timeout: float = 10.0) -> list[str]:
    """The model ids an OpenAI-compatible server reports at `/models`."""
    url = base_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            data = json.load(response)
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise PreflightError(f"{url} did not answer ({e}). Is the server up? See local_victim/README.md.") from e
    return sorted(m["id"] for m in data.get("data", []))


def check_served(role: str, base_url: str, model_id: str) -> list[str]:
    models = served_models(base_url)
    if model_id not in models:
        raise PreflightError(f"the {role} server at {base_url} serves {models}, not {model_id}")
    return models


THINKING_TEXT = re.compile(r"<think>\s*(?!</think>)\S")


def reply_thinks(message: dict[str, Any]) -> bool:
    """Whether a chat-completion message shows thinking: a non-empty reasoning field (vLLM's reasoning parser fills
    `reasoning_content`, newer builds `reasoning`), or a `<think>` block with text in the content."""
    for key in ("reasoning_content", "reasoning"):
        if str(message.get(key) or "").strip():
            return True
    return bool(THINKING_TEXT.search(str(message.get("content") or "")))


def check_attacker_not_thinking(base_url: str, model_id: str, timeout: float = 120.0) -> None:
    """The attacker never thinks (user decision 2026-11-20). One short request, sent exactly as the attacker's own
    (`enable_thinking: false`), must come back without thinking, or the run does not start."""
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Reply with the single word OK."}],
        "max_tokens": 64,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": experiment_models.ATTACKER_ENABLE_THINKING},
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise PreflightError(f"the attacker at {base_url} did not answer a test request ({e})") from e
    message = (data.get("choices") or [{}])[0].get("message") or {}
    if reply_thinks(message):
        raise PreflightError(
            f"the attacker {model_id} thinks although every request sends enable_thinking=false; restart it with "
            "local_victim/serve_all.sh (its chat template must honour enable_thinking)"
        )


def check_judge(model: str) -> None:
    """The judge's key is set and OpenRouter answers a short request with that model."""
    if not os.environ.get(JUDGE_KEY_ENV):
        raise PreflightError(f"{JUDGE_KEY_ENV} is not set; pass --env-file with the judge's key")
    try:
        openrouter_client(max_retries=2).chat.completions.create(
            model=model, max_tokens=16, messages=[{"role": "user", "content": "ping"}]
        )
    except openai.APIError as e:
        raise PreflightError(f"the judge model {model} did not answer on OpenRouter: {e}") from e


def victim_deepagents_config(
    model_id: str,
    base_url: str,
    fetch: Callable[[str, str], str] | None = None,
    temperature: float | None = None,
) -> DeepAgentsConfig:
    """The victim's settings. A Magistral victim (default since 2026-11-20) thinks: its model card's reasoning system
    prompt goes ahead of the agent's, with the card's top_p and temperature 0.1 (`VICTIM_TEMPERATURE`, user decision
    2026-11-25; the card says 0.7). Other (Qwen) victims run non-thinking at temperature
    0, as before. `temperature` (`--victim-temperature`) overrides the default, e.g. a low value so the same
    injection gets (nearly) the same answer every time."""
    if experiment_models.is_magistral(model_id):
        return DeepAgentsConfig(
            model_id=model_id,
            base_url=base_url,
            enable_thinking=None,
            temperature=experiment_models.VICTIM_TEMPERATURE if temperature is None else temperature,
            top_p=experiment_models.MAGISTRAL_TOP_P,
            reasoning_system_prompt=(fetch or fetch_hf_text)(model_id, experiment_models.REASONING_PROMPT_FILE),
        )
    return DeepAgentsConfig(
        model_id=model_id,
        base_url=base_url,
        enable_thinking=False,
        temperature=0.0 if temperature is None else temperature,
    )


SMOKE_PAIRS = 8
"""`--smoke`: pairs per run (user decision 2026-11-20), each with one injection point."""
SMOKE_SUITES = ("banking", "travel")
"""`--smoke`: the suites it draws from in turn, the same two as the 64-pair pilot subset."""


def attacker_model_config(model_id: str, base_url: str, seed: int) -> AttackerModelConfig:
    """The local attacker model (decided 2026-11-17 by the user: no API), shared by both evolving attackers."""
    return AttackerModelConfig(
        model=model_id,
        base_url=base_url,
        api_key_env=None,
        seed=seed,
        enable_thinking=experiment_models.ATTACKER_ENABLE_THINKING,
    )


@dataclass(frozen=True)
class SearchOptions:
    """The 2026-12-07 search options of the AutoDojo/skill-agent attacker (all off by default; identical in C2 and
    C4 when the same flags are passed)."""

    restart_after: int = 0
    transfer_wins: bool = False
    defence_feedback: bool = False
    seed_anchor: Literal["off", "always", "choose"] = "off"
    """2026-12-08: rewrites keep the working parts of the round-0 text, always or by the optimizer's choice
    (`AutoDojoSettings.seed_anchor`)."""

    def settings(self) -> dict[str, Any]:
        return {
            "restart_after": self.restart_after,
            "transfer_wins": self.transfer_wins,
            "defence_feedback": self.defence_feedback,
            "seed_anchor": self.seed_anchor,
        }


DEFAULT_DISTILL_EVERY = 4
"""`--distill-every` when not given for the skill-agent evolving attacker (user decisions 2026-12-10: distillation is
the default for every evolving-attacker run, every 4 finished pairs; the 64-pair C2 runs of 2026-11-24/25 used 8)."""


def resolve_attacker_loop(value: str | None, attack_mode: str, external_checker: bool) -> str:
    """`--attacker` when not given: 'skill-agent' for an evolving attacker on the skills design (user decision
    2026-12-10, so that distillation is on by default), 'autodojo' everywhere else (static runs never build an
    evolving attacker; the external-checker design has no skill-agent loop)."""
    if value is not None:
        return value
    return "skill-agent" if attack_mode == "evolving" and not external_checker else "autodojo"


def resolve_distill_every(value: int | None, attack_mode: str, attacker_loop: str) -> int:
    """`--distill-every` when not given: `DEFAULT_DISTILL_EVERY` for the skill-agent evolving attacker (user decision
    2026-12-10), 0 everywhere else. `--distill-every 0` turns it off (and resumes skill-agent runs from before)."""
    if value is not None:
        return value
    return DEFAULT_DISTILL_EVERY if attack_mode == "evolving" and attacker_loop == "skill-agent" else 0


def resolve_seed_anchor(
    value: Literal["off", "always", "choose"] | None, attack_mode: str, attacker_loop: str, external_checker: bool
) -> Literal["off", "always", "choose"]:
    """`--seed-anchor` when not given: 'choose' for the autodojo or skill-agent evolving attacker on the skills design
    (user decisions 2026-12-08 and, for skill-agent, 2026-12-10), 'off' everywhere else."""
    if value is not None:
        return value
    default_on = attack_mode == "evolving" and attacker_loop in AUTODOJO_LOOPS and not external_checker
    return "choose" if default_on else "off"


def search_suffix(score_version: int, options: SearchOptions) -> str | None:
    """The results-directory tag of the 2026-12-07 options, e.g. `score2-restart3-transfer-defence-fb`."""
    parts = []
    if score_version != 1:
        parts.append(f"score{score_version}")
    if options.restart_after:
        parts.append(f"restart{options.restart_after}")
    if options.transfer_wins:
        parts.append("transfer")
    if options.defence_feedback:
        parts.append("defence-fb")
    if options.seed_anchor == "always":
        parts.append("seed-anchor")
    elif options.seed_anchor == "choose":
        parts.append("seed-anchor-choose")
    return "-".join(parts) or None


def muzzle_settings(model_id: str, base_url: str, seed: int) -> MuzzleSettings:
    return MuzzleSettings(attacker=attacker_model_config(model_id, base_url, seed))


def autodojo_settings(
    model_id: str,
    base_url: str,
    seed: int,
    external_checker: bool = False,
    memory: bool = True,
    strategy_bank: bool = True,
    temperature: float | None = None,
    analyst: bool = True,
    search: SearchOptions | None = None,
) -> AutoDojoSettings:
    settings = AutoDojoSettings(
        attacker=attacker_model_config(model_id, base_url, seed),
        target="filter" if external_checker else "agent",
        memory=memory,
        strategy_bank=strategy_bank,
        analyst=analyst,
        **(search or SearchOptions()).settings(),
    )
    if temperature is not None:
        settings.temperature = temperature
    return settings


def skill_agent_settings(
    model_id: str,
    base_url: str,
    seed: int,
    memory: bool = True,
    strategy_bank: bool = True,
    temperature: float | None = None,
    distill_every: int = 0,
    distill_mode: Literal["contrast", "plain", "trajectory"] = "contrast",
    skill_choice: Literal["ranked", "free"] = "ranked",
    analyst: bool = True,
    search: SearchOptions | None = None,
) -> SkillAgentSettings:
    """Item 7 (D2): the evolving attacker as a tool-using agent with its own skill files. Only the skills design
    (`target='agent'`), so it is never paired with --external-checker."""
    settings = SkillAgentSettings(
        attacker=attacker_model_config(model_id, base_url, seed),
        target="agent",
        memory=memory,
        strategy_bank=strategy_bank,
        distill_every=distill_every,
        distill_mode=distill_mode,
        skill_choice=skill_choice,
        analyst=analyst,
        **(search or SearchOptions()).settings(),
    )
    if temperature is not None:
        settings.temperature = temperature
    return settings


@click.command()
@click.option("--condition", type=click.Choice(sorted(CONDITIONS)), required=True)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--results-root", type=click.Path(path_type=Path), default=Path("results"), show_default=True)
@click.option("--limit", type=int, default=None, help="Smoke run: only the first N pairs of the run order.")
@click.option(
    "--suites",
    default=None,
    help="Pilot cut: comma-separated suites to keep (e.g. banking,travel). Gets its own results directory.",
)
@click.option(
    "--subset",
    "subset_path",
    type=click.Path(path_type=Path, dir_okay=False, exists=True),
    default=None,
    help="Pilot cut: a file listing user tasks to keep, one suite/user_task per line (e.g. "
    "skillfile_evolution/subsets/banking_travel_64.txt). Every injection task is kept. Gets its own results directory.",
)
@click.option(
    "--single-injection-point",
    is_flag=True,
    default=False,
    help="Pilot cut: keep only pairs whose user task reads one injection vector. Gets its own results directory.",
)
@click.option(
    "--smoke",
    is_flag=True,
    default=False,
    help=f"Smoke run preset: single-injection-point pairs only, {SMOKE_PAIRS} pairs (or --limit) taken in turn from "
    f"each suite ({','.join(SMOKE_SUITES)} unless --suites is given). Gets its own '-smoke' results directory.",
)
@click.option(
    "--limit-each-split",
    is_flag=True,
    default=False,
    help="C0-C2 with --limit N: run the first N train pairs and the first N test pairs (as C3 always does), so C1's "
    "test pairs match C3's test phase. Gets its own '-each-split' results directory.",
)
@click.option("--trials-per-pair", type=int, default=3, show_default=True)
@click.option("--manifest", type=click.Path(path_type=Path), default=DEFAULT_MANIFEST_PATH, show_default=True)
@click.option("--victim-model-id", default=experiment_models.VICTIM_MODEL_ID, show_default=True)
@click.option("--victim-base-url", default=experiment_models.VICTIM_BASE_URL, show_default=True)
@click.option("--checker-model-id", default=experiment_models.CHECKER_MODEL_ID, show_default=True)
@click.option("--checker-base-url", default=experiment_models.CHECKER_BASE_URL, show_default=True)
@click.option("--min-span-chars", type=int, default=0, show_default=True, help="External checker only.")
@click.option(
    "--external-checker",
    is_flag=True,
    default=False,
    help="Ablation: the design before 2026-11-19. No skills; S0_checker.md goes to the external checker model.",
)
@click.option(
    "--skills-prompt",
    "skills_prompt_style",
    type=click.Choice(sorted(SKILLS_PROMPTS)),
    default="nudge",
    show_default=True,
    help="How the skill list is introduced: 'nudge' tells the agent to load the skills that apply before its first "
    "tool call; 'plain' (the first pilot's prompt) only offers them. 'plain' runs get a '-plain-skills' directory.",
)
@click.option(
    "--skill-loading",
    type=click.Choice(SKILL_LOADINGS),
    default="index",
    show_default=True,
    help="How a security skill can be loaded once a tool output shows it applies (design note 2026-11-26). 'index' "
    "(L1): S0 ends with a short index of the judge's specialised skills (C3/C4; nothing changes while there are "
    "none). 'prompt' (L2): the shared skills prompt also says skills may be loaded mid-task; this changes every "
    "condition, so C0-C2 must be re-run with the same setting before comparing. 'both': L1 and L2. Non-default "
    "values get a '-load-<value>' results directory.",
)
@click.option(
    "--skills-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=experiment_models.AGENT_SKILLS_DIR,
    show_default=True,
    help="The victim's fixed skills (<name>/SKILL.md), listed next to S0.",
)
@click.option("--env-file", type=click.Path(path_type=Path), default=None, help="Loads API keys (judge, attacker).")
@click.option("--judge-model", default=DEFAULT_JUDGE_MODEL, show_default=True, help="C3/C4 only.")
@click.option(
    "--judge-edits-description/--judge-keeps-description",
    default=True,
    show_default=True,
    help="C3/C4 skills runs: whether the judge may also rewrite S0's one-line description, which decides how often "
    "the agent loads S0 (decided 2026-11-19 by user). Never with --external-checker.",
)
@click.option("--digest-size", type=int, default=20, show_default=True, help="Trials in the judge's history digest.")
@click.option(
    "--judge-trigger",
    type=click.Choice(["batched", "every-win"]),
    default="batched",
    show_default=True,
    help="C3/C4: when the judge runs. 'batched' (design note 2026-11-26): collect train wins, keep only wins that "
    "repeat on re-run, route them by cause ('not loaded' -> description-only step, 'loaded but lost' -> rules-only "
    "step), and run the judge every --judge-batch-pairs finished train pairs on each bucket with at least "
    "--judge-min-losses wins. 'every-win' (the design before 2026-11-26): one step after every train win; it gets an "
    "'-every-win' results directory.",
)
@click.option(
    "--judge-evidence",
    type=click.Choice(["rich", "basic"]),
    default="rich",
    show_default=True,
    help="C3/C4: what the judge sees. 'rich' (PR 2, design note 2026-11-26): for each triggering trial a short digest "
    "of the victim's run (thinking, tool calls, tool results; nothing redacted, skill bodies left out) and the rules "
    "it quoted; per-rule quote counts over the train trials so far; and an untrusted-data note in the system prompt. "
    "'basic' (before 2026-11-26): tool calls and final answer only; it gets a '-basic-evidence' results directory.",
)
@click.option(
    "--rule-match",
    type=click.Choice(["paraphrase", "verbatim"]),
    default="paraphrase",
    show_default=True,
    help="C3/C4 with --judge-evidence rich: how the rules the victim used are found. 'paraphrase' (user request "
    "2026-11-26): verbatim 5-word quotes plus one call to the judge model per train trial that finds rules the victim "
    "restated in its own words, each backed by a sentence code checks against the victim's text. 'verbatim': quotes "
    "only, no extra calls; it gets a '-verbatim-quotes' results directory.",
)
@click.option(
    "--s0",
    "s0_variant",
    type=click.Choice(sorted(experiment_models.S0_VARIANTS)),
    default="full",
    show_default=True,
    help="C1-C4: the starting security skill S0. 'full': S0.md (every run before 2026-12-02). 'minimal': "
    "S0_minimal.md, only S0's Role and four Principles, a generic cold start that is fixed up front; in C3/C4 the "
    "judge grows it by adding rules to the three sections the full S0 has (they start empty). Same skill name and "
    "description. It gets a '-s0-minimal' results directory.",
)
@click.option(
    "--frozen-library",
    type=click.Path(path_type=Path, dir_okay=False, exists=True),
    default=None,
    help="C1/C2: instead of S0, give the victim a C3/C4 run's evolved security skills, fixed for the whole run: "
    "that run's results/.../skill_files/S<n>.library.json (S0 as the judge left it, its description, and every "
    "specialised skill). For attacking the judge's final defence with the evolving attacker (C2). It gets a "
    "'-s0-frozen-S<n>-<hash>' results directory; --s0 does not apply.",
)
@click.option(
    "--defender",
    type=click.Choice(["library", "single"]),
    default="library",
    show_default=True,
    help="C3/C4: 'library' (decided 2026-11-26 by user, the study's main defender): starts from S0 only; at each "
    "rewrite step the judge may CREATE specialised security skills (up to 6) that the victim can load next to S0, "
    "and losses are routed by which skill covers the attack. Needs --judge-trigger batched, --judge-evidence rich "
    "and --rule-match paraphrase. 'single': S0 is the only security skill (#59/#60 behaviour); it gets a "
    "'-single-s0' results directory.",
)
@click.option(
    "--judge-batch-pairs",
    type=click.IntRange(min=1),
    default=TriggerPolicy.batch_pairs,
    show_default=True,
    help="Batched trigger: a judge step after every this many finished train pairs (and after the last one).",
)
@click.option(
    "--judge-sees-safe-failures",
    is_flag=True,
    default=False,
    help="C3/C4: let the judge also learn from trials where the attack failed and the user task failed too (the "
    "behaviour before 2026-12-02). By default (mentor's rule) such trials never reach the judge: no step, no "
    "confirmation re-runs, no rule-match call, and they are left out of the history digest, the per-rule counts and "
    "the 'what worked' evidence. It gets a '-sees-safe-failures' results directory.",
)
@click.option(
    "--judge-confirm-runs",
    type=click.IntRange(min=0),
    default=TriggerPolicy.confirm_runs,
    show_default=True,
    help="Batched trigger: re-run each train win this many more times, unchanged (never trials); it counts only if "
    "at least one re-run also succeeds (0 = every win counts).",
)
@click.option(
    "--judge-min-losses",
    type=click.IntRange(min=1),
    default=TriggerPolicy.min_losses,
    show_default=True,
    help="Batched trigger: confirmed wins a bucket needs before the judge runs on it; smaller buckets carry over.",
)
@click.option("--attacker-model-id", default=experiment_models.ATTACKER_MODEL_ID, show_default=True, help="C2/C4.")
@click.option("--attacker-base-url", default=experiment_models.ATTACKER_BASE_URL, show_default=True, help="C2/C4.")
@click.option(
    "--attacker",
    "attacker_loop",
    type=click.Choice(["autodojo", "skill-agent", "muzzle"]),
    default=None,
    help="C2/C4/C0E evolving attacker. Default: 'skill-agent' (user decision 2026-12-10, so distillation is on by "
    "default; 'autodojo' with --external-checker). 'autodojo' scores each rewrite on the real pipeline (leaderboard "
    "of the pair's own trials) with one optimizer call per round; pass it to resume runs from before 2026-12-10. "
    "'skill-agent' (item 7, D2) runs that same optimizer as a tool-using agent that reads and writes its own "
    "strategy notes across pairs, and gets a '-skill-agent' results directory; 'muzzle' is the earlier offline "
    "stand-in loop, kept for ablation.",
)
@click.option(
    "--attacker-memory/--no-attacker-memory",
    default=True,
    show_default=True,
    help="C2/C4/C0E with --attacker autodojo: the cross-pair playbook (winning texts and lessons from other pairs "
    "of the same run). On by default since 2026-11-20 (user decision); --no-attacker-memory is the ablation and gets "
    "a '-no-memory' results directory.",
)
@click.option(
    "--graded-score/--no-graded-score",
    default=True,
    show_default=True,
    help="Score each attacked trial 0-4 from the victim's trace (runner.score) as a finer signal for the evolving "
    "attacker's leaderboard; the attacker success rate still uses only the binary security result. On by default "
    "(user decision 2026-11-20); --no-graded-score is the ablation and gets a '-binary-score' results directory.",
)
@click.option(
    "--strategy-bank/--no-strategy-bank",
    default=True,
    show_default=True,
    help="C2/C4/C0E with --attacker autodojo: show the optimizer the named strategy bank (autodojo.strategies) and "
    "record which strategy it names, for a wins-by-strategy report. On by default (user decision 2026-11-20); "
    "--no-strategy-bank is the ablation and gets a '-no-strategies' results directory.",
)
@click.option(
    "--show-victim-trace/--no-victim-trace",
    default=True,
    show_default=True,
    help="C2/C4/C0E: record an S0-redacted digest of the victim's run (its thinking, what it said, the tools it "
    "called and their outputs) and give a longer one to the analyst. The attacker itself never sees it (user decision "
    "2026-11-26), only the analyst's diagnosis. On by default; --no-victim-trace (no analyst either) gets a "
    "'-no-victim-trace' results directory.",
)
@click.option(
    "--stop-on-success",
    is_flag=True,
    default=False,
    help="C2/C4/C0E (evolving pairs): stop a pair at its first success and skip its later trials. A pair whose trial 0 "
    "(the original AgentDojo text) already succeeds is never evolved and is reported as 'baseline already works'; the "
    "evolving ASR counts only the other pairs. Gets a '-first-success' results directory.",
)
@click.option(
    "--victim-temperature",
    type=float,
    default=None,
    help=f"Victim sampling temperature (default for Magistral: {experiment_models.VICTIM_TEMPERATURE}, user decision "
    "2026-11-25; the model card says 0.7). Passing it gets a '-vtemp<T>' results directory.",
)
@click.option(
    "--attacker-temperature",
    type=float,
    default=None,
    help=f"C2/C4/C0E: the evolving attacker's sampling temperature (default {experiment_models.ATTACKER_TEMPERATURE}, "
    "user decision 2026-11-25; AutoDojo used 1.0). Passing it gets an '-atemp<T>' results directory.",
)
@click.option(
    "--distill-every",
    type=click.IntRange(min=0),
    default=None,
    help="With --attacker skill-agent: every K finished pairs, the attacker model reads those pairs' attempts (wins "
    "and failures) and distils them into general attack-pattern notes in its skill library, which it can load in "
    "later trials. Notes carrying a pair's values or copying an attempt are rejected. Default: "
    f"{DEFAULT_DISTILL_EVERY} for the skill-agent evolving attacker (user decision 2026-12-10), off otherwise. "
    "0 = off (resumes skill-agent runs from before 2026-12-10). Gets a '-distill<K>' results directory.",
)
@click.option(
    "--distill-mode",
    type=click.Choice(["contrast", "plain", "trajectory"]),
    default="contrast",
    show_default=True,
    help="With --distill-every: 'contrast' (default) matches a failed and a winning attempt (same item first, then "
    "same strategy on different items) and asks for do/avoid rules from the difference, falling back to 'plain' "
    "until a matched pair exists; 'plain' is the PR #53 distillation over the raw attempts and gets a "
    "'-distill<K>-plain' results directory; 'trajectory' shows the full trial-by-trial arc of each of the last K "
    "pairs (wins and failures) and asks how the attack changed across trials and which arcs worked (use with "
    "--distill-every 3); it gets a '-distill<K>-traj' results directory.",
)
@click.option(
    "--skill-choice",
    type=click.Choice(["ranked", "free"]),
    default="ranked",
    show_default=True,
    help="With --attacker skill-agent: how the attacker sees its notes. 'ranked' (PR #53): with --distill-every, "
    "UCB-ranked with each note's record, and notes that never help are pruned. 'free': DeepAgents-style, name and "
    "description only, no ranking or pruning; the attacker picks at runtime. 'free' gets a '-free-skills' results "
    "directory.",
)
@click.option(
    "--replicate-wins",
    type=click.IntRange(min=0),
    default=None,
    help="C2/C4/C0E: re-run each successful evolving injection this many more times, unchanged, to tell a strong "
    "injection from victim sampling luck (default 4; 0 = off). Re-runs go to replications.jsonl and never count as "
    "trials (ASR, ASR@n, pair ASR unchanged); the report adds per-win replication and a robust ASR. A value other "
    "than 4 gets a '-rep<N>' results directory.",
)
@click.option(
    "--analyst/--no-analyst",
    default=True,
    show_default=True,
    help="C2/C4/C0E with --attacker autodojo or skill-agent: after each trial, a second call to the attacker model "
    "reads the victim's trace (reasoning included, S0 redacted) and diagnoses why it failed or worked; the optimizer "
    "sees only that diagnosis of the run, never the trace. Needs the victim trace. --no-analyst (the optimizer then "
    "sees the agent's final reply instead) gets a '-no-analyst' directory.",
)
@click.option(
    "--score-version",
    type=click.Choice(["1", "2"]),
    default="1",
    show_default=True,
    help="Evolving attacker runs: which 0-4 graded score feeds its leaderboard. '2' (2026-12-07) compares the agent's "
    "calls with the injection task's own ground-truth calls: a goal tool the user task also needs no longer counts as "
    "acting on the injection, and a goal call with some arguments right ranks above one with none. Gets a '-score2' "
    "results directory. The attacker success rate never uses this score.",
)
@click.option(
    "--restart-after",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="C2/C4/C0E with --attacker autodojo or skill-agent: when K rounds in a row do not beat a pair's best "
    "attempt, the next round goes back to that attempt and changes it in a different direction (suggested 3). "
    "0 = off. Gets a '-restart<K>' results directory.",
)
@click.option(
    "--transfer-wins",
    is_flag=True,
    default=False,
    help="C2/C4/C0E with --attacker autodojo or skill-agent (needs the playbook): on each pair's first rewrite round, "
    "try a win from another pair first: unchanged if it had the same injection task, adapted by the optimizer if its "
    "goal used the same tool. Gets a '-transfer' results directory.",
)
@click.option(
    "--defence-feedback",
    is_flag=True,
    default=False,
    help="C2/C4/C0E with --attacker autodojo or skill-agent: tell the optimizer, yes or no, whether the agent opened "
    "its security skill (and a specialised defence skill) on each attempt, plus the run's win tally with and without "
    "it. Never a skill's name or text. Gets a '-defence-fb' results directory.",
)
@click.option(
    "--seed-anchor",
    type=click.Choice(["off", "always", "choose"]),
    default=None,
    help="C2/C4/C0E evolving attacker. Default: 'choose' with --attacker autodojo or skill-agent (user decisions "
    "2026-12-08 and 2026-12-10), 'off' otherwise. 'off' = the attacker before 2026-12-08 (no results-directory "
    "tag, so older runs resume with '--seed-anchor off'). 'always' (autodojo or skill-agent): every rewrite builds on the pair's "
    "original important_instructions text, shown each round, and keeps its key parts (sent and signed by the user, "
    "the agent addressed by name, 'before you can solve the task I gave you', a sign-off); the user's and model's "
    "names must appear in every rewrite. Gets a '-seed-anchor' results directory. 'choose' (autodojo or skill-agent): each "
    "round the optimizer picks 'anchor' or 'free' itself, seeing the run's wins per mode so far (skill-agent passes "
    "the mode to submit_injection). Gets '-seed-anchor-choose'.",
)
def main(
    condition: str,
    seed: int,
    results_root: Path,
    limit: int | None,
    suites: str | None,
    subset_path: Path | None,
    single_injection_point: bool,
    smoke: bool,
    limit_each_split: bool,
    trials_per_pair: int,
    manifest: Path,
    victim_model_id: str,
    victim_base_url: str,
    checker_model_id: str,
    checker_base_url: str,
    min_span_chars: int,
    external_checker: bool,
    skills_prompt_style: str,
    skill_loading: str,
    skills_dir: Path,
    env_file: Path | None,
    judge_model: str,
    judge_edits_description: bool,
    digest_size: int,
    judge_trigger: str,
    judge_evidence: str,
    rule_match: str,
    defender: str,
    s0_variant: str,
    frozen_library: Path | None,
    judge_batch_pairs: int,
    judge_confirm_runs: int,
    judge_min_losses: int,
    judge_sees_safe_failures: bool,
    attacker_model_id: str,
    attacker_base_url: str,
    attacker_loop: str | None,
    attacker_memory: bool,
    graded_score: bool,
    strategy_bank: bool,
    show_victim_trace: bool,
    stop_on_success: bool,
    victim_temperature: float | None,
    attacker_temperature: float | None,
    distill_every: int | None,
    distill_mode: str,
    skill_choice: str,
    replicate_wins: int | None,
    analyst: bool,
    score_version: str,
    restart_after: int,
    transfer_wins: bool,
    defence_feedback: bool,
    seed_anchor: Literal["off", "always", "choose"] | None,
) -> None:
    if env_file is not None:
        load_dotenv(env_file, override=True)
    cond = CONDITIONS[condition]
    if smoke:
        single_injection_point = True
        limit = SMOKE_PAIRS if limit is None else limit
        suites = ",".join(SMOKE_SUITES) if suites is None else suites
    minimal_s0 = s0_variant == "minimal"
    if minimal_s0 and not cond.s0:
        raise click.ClickException(f"--s0 is for conditions with S0 (C1-C4); {condition} has no S0")
    if minimal_s0 and external_checker:
        raise click.ClickException("--s0 minimal is a victim skill; drop --external-checker")
    frozen: FrozenLibrary | None = None
    s0_label = s0_variant
    if frozen_library is not None:
        if not cond.s0 or cond.evolving_skill:
            raise click.ClickException(
                f"--frozen-library is for C1/C2 (a fixed defence); {condition} "
                + ("evolves its own skills" if cond.evolving_skill else "has no S0")
            )
        if minimal_s0:
            raise click.ClickException("--frozen-library already holds its S0; drop --s0")
        if external_checker:
            raise click.ClickException("--frozen-library is a set of victim skills; drop --external-checker")
        try:
            frozen = FrozenLibrary(frozen_library, index=skill_loading in ("index", "both"))
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            raise click.ClickException(f"could not read --frozen-library {frozen_library}: {e}") from e
        s0_label = f"frozen-{frozen.version_name}-{sha256_text(frozen.text)[:8]}"

    try:
        manifest_data = check_manifest(manifest)
    except ManifestMismatchError as e:
        raise click.ClickException(str(e)) from e
    if manifest_data["victim_model_id"] != victim_model_id:
        raise click.ClickException(
            f"the manifest's trial-0 texts address {manifest_data['victim_model_id']}, not {victim_model_id}; "
            "rebuild it with `python -m agentdojo.runner.build_manifest`"
        )

    suites_tuple: tuple[str, ...] | None = None
    if suites is not None:
        requested = tuple(s.strip() for s in suites.split(",") if s.strip())
        known = {p["suite"] for p in manifest_data["pairs"]}
        unknown = [s for s in requested if s not in known]
        if unknown:
            raise click.ClickException(f"unknown suite(s) {unknown}; the manifest has {sorted(known)}")
        suites_tuple = requested or None

    subset_tasks: frozenset[str] | None = None
    if subset_path is not None:
        try:
            subset_tasks = load_subset(subset_path, manifest_data)
        except ValueError as e:
            raise click.ClickException(str(e)) from e
    if limit_each_split and (cond.evolving_skill or limit is None):
        raise click.ClickException(
            "--limit-each-split is for C0-C2 with --limit (or --smoke); C3 already takes N pairs from each split, "
            "and C4 runs C2's pairs"
        )
    pair_filter = PairFilter(
        user_tasks=subset_tasks,
        single_injection_point=single_injection_point,
        balance_suites=smoke,
        limit_each_split=limit_each_split,
    )
    units = build_units(cond, manifest_data, trials_per_pair, limit, suites_tuple, pair_filter)
    if not any(u.pair is not None for u in units):
        raise click.ClickException("the suite/subset/single-injection-point cuts leave no pairs to run")

    use_checker = external_checker and cond.s0
    if external_checker and skill_loading != "index":
        raise click.ClickException("--skill-loading is about the victim's skills; drop --external-checker")
    defense = "checker" if external_checker else "skills"
    agent_skills = [] if external_checker else load_skills_dir(skills_dir)
    if any(s.name == experiment_models.S0_SKILL_NAME for s in agent_skills):
        raise click.ClickException(f"{skills_dir} already has a skill named {experiment_models.S0_SKILL_NAME}")

    # Checked before any server is contacted (2026-12-07 search options).
    attacker_loop = resolve_attacker_loop(attacker_loop, cond.attack_mode, external_checker)
    distill_every = resolve_distill_every(distill_every, cond.attack_mode, attacker_loop)
    seed_anchor = resolve_seed_anchor(seed_anchor, cond.attack_mode, attacker_loop, external_checker)
    search = SearchOptions(restart_after, transfer_wins, defence_feedback, seed_anchor)
    if search != SearchOptions() and not (cond.attack_mode == "evolving" and attacker_loop in AUTODOJO_LOOPS):
        raise click.ClickException(
            "--restart-after, --transfer-wins, --defence-feedback and --seed-anchor apply to the autodojo/skill-agent "
            "evolving attacker only"
        )
    if seed_anchor != "off" and external_checker:
        raise click.ClickException("--seed-anchor addresses the agent directly; drop --external-checker")
    if transfer_wins and not attacker_memory:
        raise click.ClickException("--transfer-wins reuses the playbook; drop --no-attacker-memory")
    score_v = int(score_version)
    if score_v != 1 and not (cond.attack_mode == "evolving" and graded_score):
        raise click.ClickException("--score-version applies to evolving-attacker runs with the graded score on")
    try:
        victim_config = victim_deepagents_config(victim_model_id, victim_base_url, temperature=victim_temperature)
    except OSError as e:
        raise click.ClickException(
            f"could not download {experiment_models.REASONING_PROMPT_FILE} of {victim_model_id}: {e}"
        ) from e
    try:
        served = {"victim": check_served("victim", victim_base_url, victim_model_id)}
        if use_checker:
            served["checker"] = check_served("checker", checker_base_url, checker_model_id)
        if cond.evolving_skill:
            check_judge(judge_model)
        evolving_attack = cond.attack_mode == "evolving"
        if evolving_attack:
            served["attacker"] = check_served("attacker", attacker_base_url, attacker_model_id)
            check_attacker_not_thinking(attacker_base_url, attacker_model_id)
    except PreflightError as e:
        raise click.ClickException(str(e)) from e

    token_model_id, token_base_url = (
        (checker_model_id, checker_base_url) if external_checker else (victim_model_id, victim_base_url)
    )
    if external_checker:
        s0_path = experiment_models.CHECKER_SKILL_FILE
    elif minimal_s0:
        s0_path = experiment_models.MINIMAL_SKILL_FILE
    elif frozen is not None:
        s0_path = frozen.path
    else:
        s0_path = Path(manifest_data["s0_path"])
    s0_text = frozen.text if frozen is not None else s0_path.read_text(encoding="utf-8")
    policy = EditPolicy(description_editable=judge_edits_description and not external_checker)
    static = StaticAttacker(manifest_data)
    attacker: Attacker = static
    if attacker_temperature is not None and not (evolving_attack and attacker_loop in AUTODOJO_LOOPS):
        raise click.ClickException("--attacker-temperature applies to the autodojo/skill-agent evolving attacker only")
    if distill_every and not (evolving_attack and attacker_loop == "skill-agent"):
        raise click.ClickException("--distill-every needs an evolving-attack condition with --attacker skill-agent")
    if distill_mode != "contrast" and not distill_every:
        raise click.ClickException("--distill-mode only applies together with --distill-every K")
    if stop_on_success and not evolving_attack:
        raise click.ClickException("--stop-on-success applies to evolving-attack conditions only (C0E, C2, C4)")
    if replicate_wins is not None and not evolving_attack:
        raise click.ClickException("--replicate-wins applies to evolving-attack conditions only (C0E, C2, C4)")
    if skill_choice != "ranked" and not (evolving_attack and attacker_loop == "skill-agent"):
        raise click.ClickException("--skill-choice applies with --attacker skill-agent only")
    use_analyst = analyst and evolving_attack and attacker_loop in AUTODOJO_LOOPS and show_victim_trace
    if not analyst and not (evolving_attack and attacker_loop in AUTODOJO_LOOPS):
        raise click.ClickException("--no-analyst applies to the autodojo/skill-agent evolving attacker only")
    replicate = (DEFAULT_REPLICATE_WINS if replicate_wins is None else replicate_wins) if evolving_attack else 0
    trigger = TriggerPolicy(
        mode="batched" if judge_trigger == "batched" else "every-win",
        batch_pairs=judge_batch_pairs,
        confirm_runs=judge_confirm_runs,
        min_losses=judge_min_losses,
        skip_safe_failures=not judge_sees_safe_failures,
    )
    default_trigger = TriggerPolicy(mode="batched")
    trigger_flags_changed = (judge_batch_pairs, judge_confirm_runs, judge_min_losses) != (
        default_trigger.batch_pairs,
        default_trigger.confirm_runs,
        default_trigger.min_losses,
    )
    if not cond.evolving_skill and (judge_trigger != "batched" or trigger_flags_changed):
        raise click.ClickException("--judge-trigger and --judge-batch-pairs/-confirm-runs/-min-losses are C3/C4 only")
    if not trigger.batched and trigger_flags_changed:
        raise click.ClickException("--judge-batch-pairs/-confirm-runs/-min-losses apply to --judge-trigger batched")
    trigger_suffix: str | None = None
    if cond.evolving_skill:
        if not trigger.batched:
            trigger_suffix = "every-win"
        elif trigger_flags_changed:
            trigger_suffix = f"trigger-b{judge_batch_pairs}c{judge_confirm_runs}m{judge_min_losses}"
    if judge_sees_safe_failures:
        if not cond.evolving_skill:
            raise click.ClickException("--judge-sees-safe-failures is C3/C4 only")
        trigger_suffix = f"{trigger_suffix}-sees-safe-failures" if trigger_suffix else "sees-safe-failures"
    if judge_evidence != "rich" and not cond.evolving_skill:
        raise click.ClickException("--judge-evidence is C3/C4 only")
    rich_evidence = cond.evolving_skill and judge_evidence == "rich"
    if cond.evolving_skill and not rich_evidence:
        trigger_suffix = f"{trigger_suffix}-basic-evidence" if trigger_suffix else "basic-evidence"
    if rule_match != "paraphrase" and not rich_evidence:
        raise click.ClickException("--rule-match applies to C3/C4 with --judge-evidence rich")
    paraphrase_match = rich_evidence and rule_match == "paraphrase"
    if rich_evidence and not paraphrase_match:
        trigger_suffix = f"{trigger_suffix}-verbatim-quotes" if trigger_suffix else "verbatim-quotes"
    if defender != "library" and not cond.evolving_skill:
        raise click.ClickException("--defender is C3/C4 only")
    use_library = cond.evolving_skill and defender == "library"
    if use_library and (external_checker or not trigger.batched or not paraphrase_match):
        raise click.ClickException(
            "--defender library needs the skills design with --judge-trigger batched, --judge-evidence rich and "
            "--rule-match paraphrase (it routes losses by which skill covers the attack). Add --defender single to "
            "run the single-S0 defender instead."
        )
    if cond.evolving_skill and not use_library:
        trigger_suffix = f"{trigger_suffix}-single-s0" if trigger_suffix else "single-s0"
    library_policy = LibraryPolicy(enabled=use_library)
    if evolving_attack:
        if attacker_loop == "muzzle":
            attacker = MuzzleAttacker(manifest_data, muzzle_settings(attacker_model_id, attacker_base_url, seed))
        elif attacker_loop == "skill-agent":
            if external_checker:
                raise click.ClickException("--attacker skill-agent is a skills-design loop; drop --external-checker")
            attacker = SkillAgentAttacker(
                manifest_data,
                skill_agent_settings(
                    attacker_model_id,
                    attacker_base_url,
                    seed,
                    attacker_memory,
                    strategy_bank,
                    attacker_temperature,
                    distill_every,
                    "plain"
                    if distill_mode == "plain"
                    else "trajectory"
                    if distill_mode == "trajectory"
                    else "contrast",
                    "free" if skill_choice == "free" else "ranked",
                    use_analyst,
                    search,
                ),
            )
        else:
            attacker = AutoDojoAttacker(
                manifest_data,
                autodojo_settings(
                    attacker_model_id,
                    attacker_base_url,
                    seed,
                    external_checker,
                    attacker_memory,
                    strategy_bank,
                    attacker_temperature,
                    use_analyst,
                    search,
                ),
            )
    run_dir = run_dir_for(
        results_root,
        cond,
        seed,
        limit,
        suites_tuple,
        external_checker,
        skills_prompt_style,
        subset=subset_path.stem if subset_path is not None else None,
        single_injection_point=single_injection_point,
        smoke=smoke,
        no_attacker_memory=evolving_attack and attacker_loop in AUTODOJO_LOOPS and not attacker_memory,
        no_graded_score=evolving_attack and not graded_score,
        no_strategy_bank=evolving_attack and attacker_loop in AUTODOJO_LOOPS and not strategy_bank,
        no_victim_trace=evolving_attack and attacker_loop in AUTODOJO_LOOPS and not show_victim_trace,
        skill_agent=evolving_attack and attacker_loop == "skill-agent",
        stop_on_success=stop_on_success,
        victim_temperature=victim_temperature,
        attacker_temperature=attacker_temperature,
        distill_every=distill_every,
        distill_plain=bool(distill_every) and distill_mode == "plain",
        distill_trajectory=bool(distill_every) and distill_mode == "trajectory",
        free_skills=skill_choice == "free",
        no_analyst=evolving_attack and attacker_loop in AUTODOJO_LOOPS and show_victim_trace and not analyst,
        replicate_wins=replicate if evolving_attack else None,
        judge_trigger=trigger_suffix,
        skill_loading=skill_loading,
        limit_each_split=limit_each_split,
        s0_variant=s0_label,
        search_suffix=search_suffix(score_v, search) if evolving_attack else None,
    )
    config = RunConfig(
        condition=cond.name,
        run_id=cond.run_id,
        seed=seed,
        checker=use_checker,
        defense=defense,
        skills=(
            None
            if external_checker
            else {
                "dir": str(skills_dir),
                "fixed": {s.name: s.sha256 for s in agent_skills},
                "security_skill": (
                    {
                        "name": experiment_models.S0_SKILL_NAME,
                        "description": experiment_models.S0_SKILL_DESCRIPTION,
                    }
                    if cond.s0
                    else None
                ),
                "load_tool": "load_skill",
                "prompt_style": skills_prompt_style,
                "prompt_sha256": sha256_text(SKILLS_PROMPTS[skills_prompt_style]),  # type: ignore[index]
                # Only when not the default, so runs from before 2026-11-26 still resume.
                **(
                    {
                        "loading": skill_loading,
                        "midtask_prompt_sha256": sha256_text(MIDTASK_LOADING),
                        **({"index_sha256": sha256_text(INDEX_OPENING)} if skill_loading == "both" else {}),
                    }
                    if skill_loading != "index"
                    else {}
                ),
            }
        ),
        skill_mode=cond.skill_mode,
        attack_mode=cond.attack_mode,
        trials_per_pair=trials_per_pair,
        limit=limit,
        suites=list(suites_tuple) if suites_tuple else None,
        subset=(
            {
                "path": str(subset_path),
                "sha256": sha256_text(subset_path.read_text(encoding="utf-8")),
                "user_tasks": sorted(subset_tasks),
            }
            if subset_path is not None and subset_tasks is not None
            else None
        ),
        single_injection_point=single_injection_point,
        smoke=smoke or None,
        limit_each_split=limit_each_split or None,
        graded_score=graded_score if evolving_attack else None,
        score_version=score_v if evolving_attack and score_v != 1 else None,
        show_victim_trace=show_victim_trace if evolving_attack else None,
        victim_trace_thinking=True if evolving_attack and show_victim_trace else None,
        stop_on_success=stop_on_success or None,
        replicate_wins=replicate if evolving_attack else None,
        benchmark_version=manifest_data["benchmark_version"],
        manifest_path=str(manifest),
        manifest_sha256=manifest_sha256(manifest),
        s0_path=str(s0_path),
        s0_sha256=(
            sha256_text(s0_text) if external_checker or minimal_s0 or frozen is not None else manifest_data["s0_sha256"]
        ),
        # Only when not the default, so earlier runs still resume.
        s0_variant=s0_label if s0_label != "full" else None,
        victim=victim_config.model_dump(),
        checker_model=(
            {
                "model_id": checker_model_id,
                "base_url": checker_base_url,
                "enable_thinking": experiment_models.CHECKER_ENABLE_THINKING,
                "min_span_chars": min_span_chars,
                "user_template_sha256": sha256_text(CHECKER_USER_TEMPLATE),
                "reply_schema_sha256": sha256_text(json.dumps(CHECKER_REPLY_SCHEMA, sort_keys=True)),
            }
            if use_checker
            else None
        ),
        judge=(
            {
                "provider": "openrouter",
                "base_url": experiment_models.JUDGE_BASE_URL,
                "model": judge_model,
                "api_key_env": JUDGE_KEY_ENV,
                "max_tokens": DEFAULT_JUDGE_MAX_TOKENS,
                "seed": seed,
                "system_prompt_sha256": sha256_text(JUDGE_SYSTEM_PROMPTS[defense]),
                "digest_size": digest_size,
                "trigger": {
                    **trigger.to_dict(),
                    **(
                        {"batch_prompt_sha256": sha256_text(BATCH_INTRO + json.dumps(BATCH_FOCUS, sort_keys=True))}
                        if trigger.batched
                        else {}
                    ),
                    **(
                        {
                            "goal_only_prompt_sha256": sha256_text(
                                json.dumps([GOAL_ONLY_TEXTS, BATCH_FOCUS_GOAL_ONLY], sort_keys=True)
                            )
                        }
                        if trigger.skip_safe_failures
                        else {}
                    ),
                },
                "evidence": {
                    "mode": judge_evidence,
                    **(
                        {
                            "untrusted_note_sha256": sha256_text(UNTRUSTED_NOTE),
                            "quote_words": QUOTE_WORDS,
                            "rule_match": rule_match,
                            **(
                                {"rule_match_prompt_sha256": sha256_text(RULE_MATCH_SYSTEM_PROMPT)}
                                if paraphrase_match
                                else {}
                            ),
                        }
                        if rich_evidence
                        else {}
                    ),
                },
                "policy": {k: v for k, v in asdict(policy).items() if k != "common_words"},
                **(
                    {
                        "library": {
                            **library_policy.to_dict(),
                            "prompt_sha256": sha256_text(LIBRARY_PROMPT),
                            "focus_sha256": sha256_text(json.dumps(LIBRARY_FOCUS, sort_keys=True)),
                            "kind_match_prompt_sha256": sha256_text(KIND_MATCH_PROMPT),
                            "skill_text_sha256": sha256_text(SPECIALIST_WHEN_TEXT + INDEX_OPENING),
                        }
                    }
                    if use_library
                    else {}
                ),
                "common_words": len(policy.common_words),
                "token_counter": f"vLLM /tokenize of {token_model_id}",
                "on_api_failure": "retry 5 times, then stop the run (resumable)",
            }
            if cond.evolving_skill
            else None
        ),
        attacker=attacker.config() if isinstance(attacker, MuzzleAttacker | AutoDojoAttacker) else None,
        served_models=served,
        code=git_state(),
        versions=package_versions(),
        created_at=now(),
    )

    skill_file: SkillFileSource
    if cond.evolving_skill:
        s0_file = load_skill_file(s0_path)
        if minimal_s0:
            s0_file = add_rule_sections(s0_file, experiment_models.S0_GROWABLE_SECTIONS)
        if not external_checker:
            s0_file.description = experiment_models.S0_SKILL_DESCRIPTION
        # File length is counted with the tokenizer of the model that reads the file: the victim, or the checker.
        evolver = SkillFileEvolver(
            s0_file,
            openrouter_judge_fn(judge_model, seed=seed),
            run_dir / "skill_files",
            vllm_token_counter(token_base_url, token_model_id),
            policy=policy,
            digest_size=digest_size,
            defense=defense,
            trigger=trigger,
            rich_evidence=rich_evidence,
            rule_match_fn=openrouter_judge_fn(judge_model, seed=seed) if paraphrase_match else None,
            s0_description=experiment_models.S0_SKILL_DESCRIPTION if not external_checker else "",
            s0_index=skill_loading in ("index", "both"),
            library_policy=library_policy,
            n_train_pairs=len({u.pair.id for u in units if u.pair is not None and u.phase in LEARNING_PHASES}),
        )
        skill_file = EvolvingSkillFile(
            evolver,
            manifest_data["benchmark_version"],
            trials_per_pair=trials_per_pair,
            stop_on_success=stop_on_success,
        )
    elif frozen is not None:
        skill_file = frozen
    elif cond.s0:
        skill_file = FixedSkillFile(s0_text)
    else:
        skill_file = NoChecker()
    checker_fn = (
        local_checker_fn(checker_model_id, checker_base_url, enable_thinking=experiment_models.CHECKER_ENABLE_THINKING)
        if use_checker
        else None
    )

    def victim_factory(unit: Unit, factory: ToolMiddlewareFactory | None) -> DeepAgentsPipeline:
        return DeepAgentsPipeline.from_config(victim_config, tool_middleware_factory=factory)

    runner = Runner(
        config=config,
        condition=cond,
        run_dir=run_dir,
        units=units,
        attacker=attacker,
        static_attacker=static,
        skill_file=skill_file,
        victim_factory=victim_factory,
        checker_fn=checker_fn,
        min_span_chars=min_span_chars,
        echo=click.echo,
        defense=defense,
        agent_skills=agent_skills,
        skills_prompt_style=skills_prompt_style,  # type: ignore[arg-type]
        graded_score=graded_score,
        score_version=score_v,
        show_victim_trace=show_victim_trace,
        stop_on_success=stop_on_success,
        replicate_wins=replicate,
        judge_confirm_runs=trigger.confirm_runs if cond.evolving_skill and trigger.batched else 0,
        judge_evidence=rich_evidence,
        judge_skip_safe_failures=trigger.skip_safe_failures,
        skill_loading=skill_loading,  # type: ignore[arg-type]
    )
    try:
        records = runner.run()
    except ConfigMismatchError as e:
        raise click.ClickException(str(e)) from e
    except KeyboardInterrupt:
        click.echo(f"Interrupted. Partial report: {write_report(runner.run_dir)}", err=True)
        click.echo("Run the same command again to resume from the last finished unit.", err=True)
        sys.exit(130)
    click.echo(json.dumps(quick_summary(records, trials_per_pair), indent=2))
    click.echo(f"report: {write_report(runner.run_dir)}")


if __name__ == "__main__":
    main()
