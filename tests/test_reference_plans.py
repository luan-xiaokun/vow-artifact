from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from watermark_suite.experiments.dataset_prompt import (
    DATASET_PROMPTS,
    ResolvedPromptPopulation,
)
from watermark_suite.experiments.identity import identity_for
from watermark_suite.experiments.plan import resolve_plan
from watermark_suite.experiments.stages import default_stage_adapters
from watermark_suite.schemes.vow import (
    DEFAULT_DELTA,
    DEFAULT_GAMMA,
    DEFAULT_WINDOW_SIZE,
)


REPOSITORY = Path(__file__).resolve().parents[1]
PLAN_DIRECTORY = REPOSITORY / "experiments" / "plans"
PLAN_NAMES = (
    "quickstart.yaml",
    "tpr-token.yaml",
    "tpr-ppl.yaml",
    "fpr.yaml",
    "downstream.yaml",
    "robustness.yaml",
    "adaptive-forgery.yaml",
)


def _resolve_checkpoint(checkpoint, revision, repository):
    del repository
    selected_revision = revision or "offline-test-revision"
    return (
        checkpoint,
        selected_revision,
        f"/models/{checkpoint.replace('/', '--')}",
        {"kind": "offline-test", "commit": selected_revision},
    )


def _resolve_prompt_population(
    value,
    *,
    catalog,
    repository,
    sample_num=None,
):
    del repository
    raw = catalog.get(value, value) if isinstance(value, str) else value
    kind = raw.get("kind") if isinstance(raw, dict) else raw
    count = sample_num or (1319 if kind == "gsm8k" else 164)
    parameters = (
        {"num_shots": 4 if kind == "gsm8k" else 0}
        if kind in {"gsm8k", "humaneval"}
        else {}
    )
    policy = {
        "name": f"{kind}-offline-test",
        "revision": f"{kind}-offline-test-v1",
        "parameters": parameters,
    }
    return ResolvedPromptPopulation(
        kind=kind,
        dataset={
            "kind": kind,
            "split": "test" if kind in {"gsm8k", "humaneval"} else "train",
            "snapshot": f"{kind}-offline-snapshot",
            "selection": {
                "mode": "full",
                "count": count,
                "sample_ids": [f"{kind}:{index}" for index in range(count)],
            },
        },
        source={"kind": "offline-test"},
        prompt_policy={
            **policy,
            "identity": identity_for(policy, prefix="prompt-policy"),
        },
        generation=(
            {"stop_strings": ["Question:"]} if kind == "gsm8k" else {}
        ),
    )


@pytest.fixture
def resolve(monkeypatch):
    import watermark_suite.experiments.stages.common as common

    monkeypatch.setattr(common, "_resolve_checkpoint", _resolve_checkpoint)
    monkeypatch.setattr(DATASET_PROMPTS, "resolve", _resolve_prompt_population)

    def resolve_named(name):
        return resolve_plan(
            PLAN_DIRECTORY / name,
            repository=REPOSITORY,
            adapters=default_stage_adapters(),
        )

    return resolve_named


def test_all_reference_plans_resolve_offline(resolve):
    resolved = [resolve(name) for name in PLAN_NAMES]
    assert all(plan.stages for plan in resolved)


def _mappings(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _mappings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _mappings(child)


def test_reference_vow_default_is_h2_gamma_half_delta_three():
    assert (
        DEFAULT_WINDOW_SIZE,
        DEFAULT_GAMMA,
        DEFAULT_DELTA,
    ) == (2, 0.5, 3.0)
    for plan_name in PLAN_NAMES:
        plan = yaml.safe_load(
            (PLAN_DIRECTORY / plan_name).read_text(encoding="utf-8")
        )
        assert any(
            setting.get("method") == "vow"
            and setting.get("window_size") == DEFAULT_WINDOW_SIZE
            and setting.get("gamma") == DEFAULT_GAMMA
            and setting.get("delta") == DEFAULT_DELTA
            for setting in _mappings(plan)
        ), f"{plan_name} does not include the reference VOW operating point"


def test_reference_plans_do_not_contain_top50_branch():
    contents = "\n".join(
        (PLAN_DIRECTORY / name).read_text(encoding="utf-8")
        for name in PLAN_NAMES
    )
    assert "top50" not in contents.lower()
