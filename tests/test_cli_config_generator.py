"""Tests for the CLI config generators (CLI_DESIGN.md sec. 3.3 & 6.1).

Covers:
- registry contents (fixed lazy selection without self-registration)
- schema completeness (every ``ConfigParam`` has a non-empty comment, a
  valid type, and enum choices)
- ``--default`` emission: every schema key is emitted with its comment
- paper-default spot checks per algorithm (OPRO, GPO, TextGrad, EmoPrompt)
- override merge and CLI-string coercion
- unknown-parameter errors (without fuzzy suggestions)
- strict ``validate`` (unknown keys, algo_name mismatch)
- path resolution: default ``<cwd>/configs/<run_name>.yaml`` vs
  ``-filepath`` target, parent-directory creation, overwrite, and the
  ``Config written to:`` echo.

No YAML library is needed — the emitted config is plain text produced by
the hand-rolled commenting emitter.
"""

import os
import re

import pytest

from prompt_moo.config_generator import (
    ALGORITHM_GENERATORS,
    VALID_TYPES,
    get_config_generator,
)

#: Primary CLI names of the four generators implemented so far.
ALGOS = ("opro", "gpo", "textgrad", "emoprompt")

#: Expected registry aliases (primary names + CLI aliases).
EXPECTED_NAMES = {
    "opro",
    "gpo",
    "textgrad",
    "text-g",
    "tg",
    "emoprompt",
    "emo_prompt",
}


def generator(name: str):
    """Instantiate the registered generator class for *name*."""
    return get_config_generator(name)()


def render_default(g, run_name: str = "probe") -> str:
    """Emit the default config of *g* as YAML text (no file IO)."""
    from prompt_moo.config_generator import _CommentingYamlEmitter

    cfg = g.default_config(run_name=run_name).model_dump()
    return _CommentingYamlEmitter(g, cfg).render()


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_registry_contains_all_generators_and_aliases():
    assert EXPECTED_NAMES == set(ALGORITHM_GENERATORS)
    assert get_config_generator("tg") is get_config_generator("textgrad")
    assert get_config_generator("text-g") is get_config_generator("textgrad")
    assert (
        get_config_generator("emo_prompt")
        is get_config_generator("emoprompt")
    )


@pytest.mark.unit
def test_get_config_generator_unknown_name_raises():
    with pytest.raises(KeyError, match="Unknown algorithm"):
        get_config_generator("nope")


# ---------------------------------------------------------------------------
# Schema completeness
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("algo", ALGOS)
def test_every_param_has_valid_type_comment_and_enum_choices(algo):
    for param in generator(algo).params:
        assert param.type in VALID_TYPES, (
            f"{algo}: bad type {param.type!r} on {param.key!r}"
        )
        assert param.comment and param.comment.strip(), (
            f"{algo}: empty comment on {param.key!r}"
        )
        if param.type == "enum":
            assert param.choices, f"{algo}: enum without choices: {param.key!r}"


@pytest.mark.unit
@pytest.mark.parametrize("algo", ALGOS)
def test_algo_name_matches_registry_and_schema(algo):
    g = generator(algo)
    assert g.algo_name == algo
    assert any(p.key == "algo_name" for p in g.params)


# ---------------------------------------------------------------------------
# --default emission: every key, every comment, paper defaults
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("algo", ALGOS)
def test_default_emission_contains_every_key_with_comment(algo):
    g = generator(algo)
    text = render_default(g)
    for param in g.params:
        leaf = param.key.rsplit(".", 1)[-1]
        assert re.search(rf"(?m)^[ ]*{re.escape(leaf)}:", text), (
            f"{algo}: key {param.key!r} not emitted"
        )
        first_comment_line = param.comment.strip().split("\n")[0].strip()
        assert f"# {first_comment_line}" in text, (
            f"{algo}: comment for {param.key!r} not emitted"
        )


@pytest.mark.unit
@pytest.mark.parametrize("algo", ALGOS)
def test_default_emission_traces_default_config_tree(algo):
    """Every leaf of default_config() shows up as a rendered key value."""
    g = generator(algo)
    cfg = g.default_config(run_name="probe").model_dump()
    text = render_default(g)
    rendered_lines = [line.strip() for line in text.splitlines()]

    def assert_leaf(node, path=""):
        if isinstance(node, dict):
            for key, value in node.items():
                assert_leaf(value, f"{path}.{key}" if path else key)
        else:
            # The leaf's last path component renders as `key: value`.
            leaf = path.rsplit(".", 1)[-1]
            assert any(
                line.startswith(f"{leaf}:") and not line.startswith("#")
                for line in rendered_lines
            ), f"{algo}: leaf {path!r} not rendered"

    assert_leaf(cfg)


@pytest.mark.unit
@pytest.mark.parametrize(
    "algo,expected",
    [
        (
            "opro",
            [
                "k: 20",
                "num_candidates: 8",
                "num_task_demonstrations: 3",
                "trajectory_order: worst_to_best",
                "use_fixed_training_batch: true",
            ],
        ),
        (
            "gpo",
            [
                "k: 7",
                "warmup_steps: 0",
                "initial_step_size: 25",
                "final_step_size: 5",
                "trajectory_strategy: relevance",
                "embedding_model_name: mixedbread-ai/mxbai-embed-xsmall-v1",
                "trajectory_order: worst_to_best",
                "use_textual_feedback: false",
            ],
        ),
        (
            "textgrad",
            [
                "loss_task_strategy: separate_tasks",
                "gradient_task_strategy: separate_tasks",
                "optimizer_task_strategy: combine_all_tasks",
                "validation_metric: mae",
                "validation_gate_samples: 100",
                "loss_batch_size: 1",
                "gradient_batch_size: 1",
            ],
        ),
        (
            "emoprompt",
            [
                "population_size: 5",
                "p_mutate: 0.5",
                "num_candidates: 3",
                "aggregation_mode: auto",
                "dataset_name: BRIGHTER",
                "use_fixed_training_batch: true",
            ],
        ),
    ],
)
def test_paper_defaults_are_emitted(algo, expected):
    lines = {line.strip() for line in render_default(generator(algo)).splitlines()}
    for line in expected:
        assert line in lines, f"{algo}: expected rendered line {line!r}"


@pytest.mark.unit
@pytest.mark.parametrize("algo", ALGOS)
def test_emitted_meta_and_output_follow_run_name(algo):
    from prompt_moo.config_generator import _quote_string

    text = render_default(generator(algo), run_name="my_awesome_run")
    lines = {line.strip() for line in text.splitlines()}
    assert "name: my_awesome_run" in lines
    assert f"algo_name: {algo}" in lines
    expected_dir = _quote_string(os.path.join("outputs", "my_awesome_run"))
    assert f"dir: {expected_dir}" in lines


# ---------------------------------------------------------------------------
# Overrides: merge, coercion, enum checking, unknown keys
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_apply_overrides_coerces_cli_strings():
    g = generator("opro")
    cfg = g.default_config(run_name="t").model_dump()
    cfg = g.apply_overrides(
        g.from_values(cfg),
        {
            "run.steps": "12",
            "run.batch_size": "8",
            "llm.temperatures.task": "0.25",
            "llm.family_config.endpoint_env_vars": "AG0,AG3",
            "algorithm.use_fixed_training_batch": "false",
        },
    )
    cfg = cfg.model_dump()
    assert cfg["run"]["steps"] == 12 and isinstance(cfg["run"]["steps"], int)
    assert cfg["run"]["batch_size"] == 8 and isinstance(
        cfg["run"]["batch_size"], int
    )
    assert cfg["llm"]["temperatures"]["task"] == 0.25
    assert cfg["llm"]["family_config"]["endpoint_env_vars"] == ["AG0", "AG3"]
    assert cfg["algorithm"]["use_fixed_training_batch"] is False


@pytest.mark.unit
def test_apply_overrides_dotted_algorithm_k_coerces_via_schema_type():
    """Morphic CLI contract: ``--algorithm.k 7``-style dotted overrides
    arrive as strings and must coerce through the schema type (int)."""
    g = generator("opro")
    cfg = g.default_config(run_name="t").model_dump()
    cfg = g.apply_overrides(g.from_values(cfg), {"algorithm.k": "7"})
    cfg = cfg.model_dump()
    assert cfg["algorithm"]["k"] == 7
    assert isinstance(cfg["algorithm"]["k"], int)


@pytest.mark.unit
@pytest.mark.parametrize(
    "enum_cls,raw",
    [
        ("TrajectoryOrder", "worst_to_best"),
        ("TrajectoryStrategy", "relevance"),
        ("AggregationMode", "auto"),
        ("TaskStrategy", "separate_tasks"),
        ("EvoStrategy", "ga"),
        ("EmoSamplerStrategy", "nsga2"),
        ("EmoChildDecision", "mutate"),
        ("GepaTaskStrategy", "separate_tasks"),
    ],
)
def test_shared_enums_round_trip_json(enum_cls, raw):
    """Enum round-trip (``json -> object -> json``) for every serialized enum."""
    import json

    from prompt_moo import types as moo_types

    from morphic import AutoEnum, Typed

    cls = getattr(moo_types, enum_cls)
    assert issubclass(cls, AutoEnum)

    class Genome(Typed):
        choice: cls

    for member in cls:
        payload = json.dumps({"choice": member.value})
        genome = Genome.model_validate_json(payload)
        assert genome.choice is member
        assert json.loads(genome.model_dump_json()) == json.loads(payload)
        assert json.loads(json.dumps(member)) == member.value
        assert member == member.value
        assert member != "not_a_member"
        assert str(member) == member.value
        assert {member: "found"}[member.value] == "found"
    assert cls(raw).value == raw


@pytest.mark.unit
@pytest.mark.parametrize("strategy", ["ga", "de"])
def test_evo_sampler_preserves_strategy_dispatch(strategy):
    from types import SimpleNamespace

    from prompt_moo.algorithm.evo_prompt import EvoPromptSampler
    from prompt_moo.types import EvoStrategy

    population = [SimpleNamespace(fitness_score=float(i)) for i in range(3)]
    sampler = EvoPromptSampler.model_validate_json(
        '{"strategy": "' + strategy + '"}'
    )
    assert sampler.strategy is EvoStrategy(strategy)
    assert len(sampler.sample_parents(population, 2)) == 2
    assert sampler.model_dump(mode="json")["strategy"] == strategy


@pytest.mark.unit
def test_prompt_trajectory_order_round_trips_through_typed():
    """Typed model coerces ``order`` from string and serializes back to it."""
    from prompt_moo.prompt_trajectory import PromptTrajectory
    from prompt_moo.types import TrajectoryOrder

    traj = PromptTrajectory(
        k=5, order="worst_to_best", metric_priority="accuracy"
    )
    assert traj.order is TrajectoryOrder.WORST_TO_BEST
    assert traj.model_dump(mode="json")["order"] == "worst_to_best"
    revived = PromptTrajectory.model_validate_json(traj.model_dump_json())
    assert revived.order is TrajectoryOrder.WORST_TO_BEST


@pytest.mark.unit
def test_morphic_cli_contract_documents_nested_overrides():
    """The schema source documents the executable positional CLI contract."""
    from prompt_moo.config_generator import MORPHIC_CLI_CONTRACT

    assert "main.yaml" in MORPHIC_CLI_CONTRACT
    assert "--train.steps 5" in MORPHIC_CLI_CONTRACT
    assert "--eval.eval-metrics" in MORPHIC_CLI_CONTRACT
    assert "--run.output-dir outputs/run" in MORPHIC_CLI_CONTRACT


@pytest.mark.unit
@pytest.mark.parametrize("algo", ALGOS)
def test_apply_overrides_merge_replaces_nested_values(algo):
    g = generator(algo)
    cfg = g.default_config(run_name="t").model_dump()
    out = g.apply_overrides(g.from_values(cfg), {"run.steps": 3, "run.name": "renamed"})
    assert out is not cfg
    cfg = out.model_dump()
    assert cfg["run"]["steps"] == 3
    assert cfg["run"]["name"] == "renamed"


@pytest.mark.unit
def test_apply_overrides_rejects_invalid_enum_choice():
    g = generator("gpo")
    cfg = g.default_config(run_name="t").model_dump()
    with pytest.raises(ValueError):
        cfg = g.apply_overrides(g.from_values(cfg), {"algorithm.trajectory_strategy": "nonsense"})
        cfg = cfg.model_dump()


@pytest.mark.unit
@pytest.mark.parametrize("algo", ALGOS)
def test_apply_overrides_unknown_key_raises_with_suggestion(algo):
    g = generator(algo)
    cfg = g.default_config(run_name="t").model_dump()
    with pytest.raises(ValueError, match="Unknown parameter") as exc_info:
        cfg = g.apply_overrides(g.from_values(cfg), {"run.stp": 1})
        cfg = cfg.model_dump()
    assert "did you mean" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# Strict validate()
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("algo", ALGOS)
def test_validate_requires_user_supplied_secrets(algo):
    """Option A (CLI_DESIGN.md 4.1.4): the unedited --default file fails
    validation until the user fills in api_base and endpoint_env_vars."""
    g = generator(algo)
    cfg = g.default_config(run_name="t").model_dump()
    with pytest.raises(ValueError, match="llm.family_config.api_base"):
        g.validate(g.from_values(cfg))

    cfg["llm"]["family_config"]["api_base"] = "https://user.example/v1"
    with pytest.raises(
        ValueError, match="llm.family_config.endpoint_env_vars"
    ):
        g.validate(g.from_values(cfg))


@pytest.mark.unit
@pytest.mark.parametrize("algo", ALGOS)
def test_validate_accepts_config_with_user_fields_filled(algo):
    g = generator(algo)
    cfg = g.default_config(run_name="t").model_dump()
    cfg["llm"]["family_config"]["api_base"] = "https://user.example/v1"
    cfg["llm"]["family_config"]["endpoint_env_vars"] = ["MY_API_KEY_VAR"]
    g.validate(g.from_values(cfg))


@pytest.mark.unit
@pytest.mark.parametrize("algo", ALGOS)
def test_validate_deleted_family_config_block_uses_registry_fallback(algo):
    """Deleting the whole family_config block requires nothing: llm.family
    alone selects the LLM_CONFIGS fallback entry."""
    g = generator(algo)
    cfg = g.default_config(run_name="t").model_dump()
    del cfg["llm"]["family_config"]
    g.validate(g.from_values(cfg))


@pytest.mark.unit
@pytest.mark.parametrize("algo", ALGOS)
def test_user_secrets_are_not_defaulted(algo):
    """api_base and API-key env var names must never be emitted as defaults."""
    text = render_default(generator(algo))
    lines = {line.strip() for line in text.splitlines()}
    assert "api_base: null" in lines
    assert "endpoint_env_vars: null" in lines
    assert not any("openrouter.ai" in line for line in lines)
    assert not any("AG0" in line for line in lines)


@pytest.mark.unit
@pytest.mark.parametrize("algo", ALGOS)
def test_deepseek_llm_details_are_emitted_from_llm_configs(algo):
    """Everything except api_base/endpoint_env_vars must be present —
    derived from config.py::LLM_CONFIGS['DeepSeek'] (dedup requirement)."""
    lines = {
        line.strip()
        for line in render_default(generator(algo)).splitlines()
    }
    for line in [
        "family: DeepSeek",
        "load_balancing: RoundRobin",
        "reasoning: false",
        "max_concurrent: 10",
        "name: openai/openrouter/deepseek/deepseek-v4-flash",
        "name: openai/openrouter/deepseek/deepseek-v4-pro",
        "max_calls_5h: 30000",
        "max_calls_5h: 3000",
        "budget_5h_usd: 7.0",
        "budget_5h_usd: 3.0",
    ]:
        assert line in lines, f"{algo}: expected rendered line {line!r}"


@pytest.mark.unit
@pytest.mark.parametrize("algo", ALGOS)
def test_validate_rejects_unknown_leaf_and_foreign_algo_name(algo):
    g = generator(algo)

    cfg = g.default_config(run_name="t").model_dump()
    cfg["llm"]["family_config"]["api_base"] = "https://user.example/v1"
    cfg["llm"]["family_config"]["endpoint_env_vars"] = ["MY_KEY"]
    cfg["bogus"] = 1
    with pytest.raises(ValueError, match="Unknown config key"):
        g.validate(g.from_values(cfg))

    cfg = g.default_config(run_name="t").model_dump()
    cfg["llm"]["family_config"]["api_base"] = "https://user.example/v1"
    cfg["llm"]["family_config"]["endpoint_env_vars"] = ["MY_KEY"]
    cfg["algo_name"] = "definitely_not_this_algo"
    with pytest.raises(ValueError, match="algo_name mismatch"):
        g.validate(g.from_values(cfg))


# ---------------------------------------------------------------------------
# generate(): path resolution and echo
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_generate_default_path_and_echo(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    g = generator("textgrad")

    target = g.generate(run_name="tg_probe", echo=True)
    emitted = tmp_path / "configs" / "tg_probe.yaml"
    assert emitted.exists()
    assert target == str(emitted) and os.path.isabs(target)

    cap = capsys.readouterr().out
    assert f"Config written to: {target}" in cap

    content = emitted.read_text(encoding="utf-8")
    assert "name: textgrad" in content
    assert "algo_name:" not in content
    assert "name: tg_probe" in content


@pytest.mark.unit
def test_generate_filepath_target_creates_parents_and_overwrites(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    g = generator("gpo")

    target = g.generate(
        run_name="r1", filepath="nested/deep/cfg.yaml", echo=False
    )
    assert target == str(tmp_path / "nested" / "deep" / "cfg.yaml")
    assert (tmp_path / "nested" / "deep" / "cfg.yaml").exists()

    # Overwrite with a different run name; the new run name must win.
    g.generate(run_name="r2", filepath="nested/deep/cfg.yaml", echo=False)
    content = (tmp_path / "nested" / "deep" / "cfg.yaml").read_text(
        encoding="utf-8"
    )
    assert "name: r2" in content
    assert "name: r1" not in content


@pytest.mark.unit
def test_generate_default_run_name_matches_timestamp_pattern(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    target = generator("opro").generate(echo=False)
    assert os.path.isabs(target)
    name = os.path.basename(target)
    assert re.fullmatch(r"opro_\d{8}_\d{6}\.yaml", name), name


@pytest.mark.unit
@pytest.mark.parametrize("algo", ALGOS)
def test_generate_with_overrides_writes_merged_values(
    algo, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    g = generator(algo)
    target = g.generate(
        {"run.steps": 11, "run.name": "stepped"},
        run_name="ignored_file_name",
        echo=False,
    )
    content = open(target, encoding="utf-8").read()
    assert "steps: 11" in content
    assert "name: stepped" in content