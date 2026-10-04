# PromptMOO — Ordered Actionable Sequence (from Parth 03Oct2025 discussion + pitched CLI)

**Source:** `Parth 03Oct2025.md` (2194-line transcript, Parth + Abhishek) + pitched `CLI_DESIGN.md` / `CLI_DESIGN.html` (single-run `promptmoo` proposal) + current codebase (`src/prompt_moo/`, `expt/run_demo.py`, `src/prompt_moo/config_generator.py`).

**Ordering guarantee:** each step only adds or depends on previous steps. No later step rewrites an earlier step's work. Foundation types first, CLI last.

**What changed vs the pitched HTML:** the transcript explicitly rejects stateful dataset/LLM registration inside library code, the 3-step `generate → edit → run` chain as the primary path, single `cli.py`, Ray, and test-set evaluation inside `train`. Steps below implement the revised direction directly instead of building the old design and then churning it.

---

## Step 1 — Lock Morphic as the config/CLI substrate (no algorithm logic change)

**Context:** Abhishek: don't rebuild parsing/typing; Morphic already has Registry + Typed + one-line YAML/CLI instantiation + nested overrides + `AutoEnum` for genome serialization (`Parth 03Oct2025.md` ~27:27–30:36, ~47:13–52:24). Custom mapping code from config dict to class is an anti-pattern; class itself should be the schema (~24:20).

**What to do:**
1. Keep existing `src/prompt_moo/config_generator.py` (`ConfigParam`, `AlgorithmConfigGenerator`, commenting emitter, 4 registered generators: `opro`, `gpo`, `textgrad`, `emoprompt`) as the schema source. Do not rewrite it in this step.
2. Add Morphic-native CLI nesting contract in one place (new `src/prompt_moo/cli/common.py` in Step 7 will consume it):
   - `python` example of intended invocation: `--dataset <file> --dataset.tasks anger,fear --algorithm <file> --algorithm.k 20 --prompt <file> --run.output_dir outputs/x`
   - Document that `--<section> <file>` + `--<section>.<key> <val>` dotted overrides must compose (Morphic handles this; no hand parser).
3. Adopt `AutoEnum` for all enums that serialize (trajectory order/strategy, aggregation mode, reasoning level, task strategies). Replace `Literal[...]` / raw strings in `src/prompt_moo/algorithm/*.py` and `src/prompt_moo/prompt_template.py` where they cross JSON/parquet boundaries.
4. Verify: `python -m pytest tests/test_cli_config_generator.py -q` still passes; add one test that a dotted override (`algorithm.k=7`) coerces via schema type.

**Files:** `src/prompt_moo/config_generator.py` (additive only), `src/prompt_moo/algorithm/*.py` (enum types only), `tests/test_cli_config_generator.py`.

**Acceptance:** no constructor signatures change; all current tests pass; enum round-trip (`json → object → json`) covered.

**Do NOT do:** no `cli.py`, no registry manifests, no dataset/LLM refactor yet. This prevents churn: everything below builds on these types.

---

## Step 2 — Collapse to one LLM primitive wrapping SlowBurn; remove Ray

**Context:** Decisions: remove Ray entirely, keep SlowBurn (`Parth 03Oct2025.md` ~15:40–16:42). Don't re-expose every SlowBurn/LiteLLM knob; be opinionated (~22:30–23:00, ~22:30, ~24:xx). LLM class is primitive (batch API calls only, no role knowledge); role depends on LLM, not vice versa (~33:02–34:16). Single API key, not list; multi-key load-balancing stays a SlowBurn capability but is not a P0 PromptMOO API (~22:27–24:43). `reasoning` is enum `none|low|medium|high|xhigh|max`, not bool (~21:26). `api_base` optional/`null` (fall back to LiteLLM prefix mapping e.g. `openai/gpt-...`); `api_key` required but config stores only the env-var name, value stays in `.env` with generic default `PROMPTMOO_API_KEY` (~19:03–21:14, ~30:00–32:03). Pricing/budgets optional, not required (~17:04).

**What to do:**
1. In `src/prompt_moo/algo_builder.py` (+ `src/prompt_moo/config.py::LLM_CONFIGS`, `promptmoo_config.defaults`): create/keep one `create_role_llm` / balancing-pool path that takes `(model_name, api_base|None, api_key_name, reasoning_enum, max_tokens, timeout, temperature, max_concurrent)` with permissive defaults (`timeout 300s`, `max_tokens 16000`, `max_concurrent 10`, `num_retries 10`).
2. Delete Ray imports/paths if any remain; ensure `AlgorithmBuilder.build_llms()` is the sole pool constructor and stops workers in `finally` (pattern in `expt/run_demo.py::run_single`).
3. Change `reasoning: bool` → `reasoning_enum`; `endpoint_env_vars: list` → `api_key_name: str = "PROMPTMOO_API_KEY"`; `api_base: str` → `Optional[str] = None`; move `temperatures/timeouts/max_tokens/limits/retry` under per-role LLM defaults, not dataset/run.
4. Update the 4 existing generators' `llm.*` defaults to emit the new shape (keep old keys as deprecated aliases for one release if tests depend on them).

**Files:** `src/prompt_moo/algo_builder.py`, `src/prompt_moo/config.py`, `src/prompt_moo/config_generator.py` (`_role_params`, `_build_common_params`), `expt/run_demo.py` (reference only).

**Acceptance:** unit test builds 4 role pools with stubbed SlowBurn, asserts single-key resolution, `api_base=None` path works, `reasoning` enum validates, no `ray` import in repo (`grep -r "ray"` clean except comments).

**Do NOT do:** no per-algorithm temperature reshuffle yet (Step 4); no registry JSONs under library code (rejected below).

---

## Step 3 — Make Dataset config-instantiable (File vs HuggingFace); move prompt fields out

**Context:** Rejects stateful `promptmoo --register-dataset` manifest (`promptmoo.datasets.json` + `~/.promptmoo/`) as primary path: state is hard to debug; prefer `Dataset` as config with `path → parquet/CSV` or `HF dataset + optional token`, instantiated at runtime via dynamic subclass creation inside a function (~34:20–42:45). Agreed shape: base `Dataset` + two subclasses `FileDataset` / `HuggingFaceDataset`, selected by `dataset.mode`, flat params under `dataset:` like `algorithm.name` pattern (~42:41–44:28). `prompt_prefix` / `evaluation_directive` / `task_output_formats` are not dataset properties — move them to prompt/algorithm even though they live in `Dataset` today (~44:28–45:32). `eval_batch_size`, `loss_batch_size`, `gradient_batch_size` belong to algorithm, not dataset (~22:14–22:43). Support `train/val/test` split config here (train command uses train+val; test reserved for eval).

**What to do:**
1. In `src/prompt_moo/data_input.py`: add `FileDataset(Dataset)` (`path`, `format: parquet|csv`, `data_dir`) and `HuggingFaceDataset(Dataset)` (`hf_id`, `hf_token_env|None`, `split_map`). Keep `BRIGHTER`, `WildGuard`, `SummEval` in `expt/dataset/*.py` working as-is via thin adapters (no rewrite of their `setup()` logic).
2. Remove `prompt_prefix` / `evaluation_directive` reads from dataset construction path; thread them from `prompt:` / `algorithm.initial_prompt` instead (see Step 5). Keep ClassVars as deprecated fallbacks for one release.
3. Add `dataset.mode: file|huggingface`, `dataset.train_size/test_size/val_size|val_fraction/seed/tasks` to common schema. `setup(base_dir=...)` stays idempotent (reuse existing `-train.parquet` / `-test.parquet`).
4. Explicitly **do not** implement `src/prompt_moo/dataset_registry.py` manifest or `registery/dataset_registry.py` from `CLI_DESIGN.md` §3.6. If a convenience alias list is needed later, it lives in user config (`~/.promptmoo/`), not library code.

**Files:** `src/prompt_moo/data_input.py`, `expt/dataset/brighter.py`, `expt/dataset/wildguard.py`, `expt/dataset/summeval.py`, `src/prompt_moo/config_generator.py` (common `dataset:` block).

**Acceptance:** construct both subclasses purely from YAML dict (no `sys.path.insert`, no pre-registration); existing dataset tests + `setup()` idempotency pass; `grep prompt_prefix src/prompt_moo/data_input.py` shows no required read.

---

## Step 4 — Align algorithm classes to 1-to-1 YAML mapping; finish generator coverage

**Context:** One-to-one mapping: `algorithm.name` selects class via Registry, remaining flat keys instantiate it; base holds common (`name`, `steps`, `batch_size`, `eval_every`, `task`+`optimizer` LLM, `initial_prompt`), subclasses add only what they need (TextGrad validation gate, EmoPrompt population, COPLE lexical search, etc.) (~24:20–27:13, ~28:31–29:13). `initial_prompt: str | list[str]` (singular key; EmoPrompt accepts list) — fixes `initial_prompt` vs `initial_prompts` confusion (~45:40–47:13). Only TextGrad uses all four LLM roles; most use task+optimizer; COPLE task-only (~28:02–29:44).

**What to do:**
1. Audit `src/prompt_moo/prompt_algorithm.py::PromptAlgorithm` (base) vs `src/prompt_moo/algorithm/{opro,gpo,textgrad,pe2,evo_prompt,emoprompt,cople,gepa}.py`: move common knobs to base, role-specific to subclass; enforce quirks already documented in `CLI_DESIGN.md` §3.4 (`TextGrad loss_batch=grad_batch=1 + validation_metric`, `EmoPrompt use_fixed_training_batch=True`, `COPLE task-only`, `OPRO/GPO task+optimizer`).
2. Add missing colocated generators next to their classes (same pattern as `OproConfigGenerator`, `GpoConfigGenerator`, `TextGradConfigGenerator`, `EmoPromptConfigGenerator`): `Pe2ConfigGenerator`, `EvoPromptConfigGenerator`, `CopleConfigGenerator`, `GepaConfigGenerator` (experimental marker). Each self-registers via `register_config_generator`.
3. Sync per-algorithm paper defaults (OPRO `k=20/cand=8/demo=3`, GPO `k=7/decay`, TextGrad `0.1/0.7 + gate`, etc. per `CLI_DESIGN.md` §4.2) as `temperature_defaults` + `run_defaults` + `params`.

**Files:** `src/prompt_moo/prompt_algorithm.py`, `src/prompt_moo/algorithm/*.py`, `src/prompt_moo/config_generator.py`, `tests/test_cli_config_generator.py` (extend `ALGOS`/`EXPECTED_NAMES` to 8).

**Acceptance:** `get_config_generator(<all 8 names + aliases>)` resolves; `build_algorithm(config, ctx)` constructs each class with no extra mapping layer; `pytest tests/test_cli_config_generator.py tests/test_opro.py tests/test_gpo.py tests/test_textgrad.py tests/test_emoprompt.py tests/test_pe2.py tests/test_cople.py -q` passes.

---

## Step 5 — Make PromptTemplate a self-contained JSON artifact (ID + pointer)

**Context:** Train creates many prompts; eval/run must point to exactly one without exploring the run dir. Decision: each unique prompt gets its own JSON file + stable ID; parquet observer stores pointer/ID, not full text; `best` stamped at end; eval/run take `--prompt <json>` only (`Parth 03Oct2025.md` ~35:28–41:35). JSON must be sufficient to run standalone (instructions + skeleton/prefix + `input_keys` + output task types + `task_output_formats/mappings`) so it can be shared without the run dir (~40:43–41:35). Pareto handling: EmoPrompt writes `pareto_fronts/` + per-member evidence; eval defaults to single prompt (or explicit front ensemble), not implicit full-front scoring (~01:01–01:03).

**What to do:**
1. In `src/prompt_moo/prompt_template.py`: add `to_json(path) / from_json(path)`, `prompt_id`, `input_keys: list[str]`, `output_task_types`, `task_output_formats/mappings`, `evaluation_directive`. Keep `render_instructions / render_task_prompt / render_for_optimizer` unchanged.
2. In `src/prompt_moo/prompt_algorithm.py::train`: on every admitted prompt write `<output_dir>/prompts/<id>.json`; eval parquet rows store `prompt_id`; write `best.json` (or `best_id.txt`) + `run_summary.json` pointer.
3. Add `select`/`export` helper (used by CLI Step 7): `export --run <dir> --id <best|id> --out <path>` copies one JSON out.

**Files:** `src/prompt_moo/prompt_template.py`, `src/prompt_moo/prompt_algorithm.py`, `src/prompt_moo/algorithm/emoprompt.py` (front snapshots), `src/prompt_moo/observability.py` (pointer column).

**Acceptance:** after any `train`, `prompts/*.json` + `best.json` exist; `PromptTemplate.from_json(best.json)` renders without dataset/run context; e2e test asserts parquet contains `prompt_id` not inlined text.

---

## Step 6 — Split train / eval / infer semantics in code (stop test-eval inside train)

**Context:** Executive decision: `train` works on train+validation only (validation metrics for selection/gating); separate `test` set runs only via `eval` which expects ground truths and can score 40 different metrics vs training metric; third command `run` is pure inference on unlabeled data, no metrics (`Parth 03Oct2025.md` ~01:10–01:14). Current `algo.train` + `run_demo.py` evaluates test every `eval_every` — must change (~01:05–01:11, ~01:21). Eval reading only train logs is rejected as useless; eval must re-execute the exported prompt on a (possibly different) test set (~01:04–01:07).

**What to do:**
1. In `PromptAlgorithm.train`: replace test-set periodic eval with validation-split eval (`val_fraction` or explicit `val_size` from Step 3); keep `eval_every/eval_initial/first/last` flags but point them at val. Gate (TextGrad `validation_metric`) uses val.
2. Implement `evaluate(prompt_json, dataset_test, metrics: list[str]) → metrics.json + figure/table` reusing `src/prompt_moo/analysis.py` + `Metric.compute` (same logic as `run_demo.extract_metrics` + HVI post-pass). No observer-grade logging (lightweight).
3. Implement `infer(prompt_json, dataset_unlabeled) → predictions.parquet/csv` (task LLM only, no truths required).
4. Migrate `expt/run_demo.py` toggles (`STEPS/BATCH_SIZE/RUNS/DATASET/ALGORITHM`) to call the new paths; keep it as thin demo driver, not the product API.

**Files:** `src/prompt_moo/prompt_algorithm.py`, `src/prompt_moo/analysis.py`, `src/prompt_moo/metrics.py`, `expt/run_demo.py`, `expt/*.ipynb` (notes only).

**Acceptance:** train on BRIGHTER/WildGuard touches only train/val files; eval on held-out test with different metric list succeeds from exported `best.json`; infer on truth-less CSV succeeds; old "test every step inside train" path removed.

---

## Step 7 — Build `src/prompt_moo/cli/` with train / eval / run (+ export); no stateful registries

**Context:** Single `cli.py` will become enormous; use `cli/` dir with one file per command + shared common (`Parth 03Oct2025.md` ~30:37–31:58). `generate → edit → use` is too many steps; primary path is direct overrides + file refs (`~33:03`). Registry JSONs must not live in library code; defaults in code are fine (~31:58–32:37). Dataset/LLM resolution is stateless config instantiation (Steps 2–3), so no `--register-*` state machine.

**What to do:**
1. Create `src/prompt_moo/cli/`:
   - `python` files: `common.py` (Morphic parsing, `--section file` + `--section.key val` merge, `difflib` unknown-key hints, `temp_config` scoping, worker `stop()` in `finally`, `Run complete:` / `Config written to:` echoes), `train.py` (`train --dataset d.yaml --algorithm a.yaml --prompt p.yaml --run r.yaml [--out dir]`), `eval.py` (`eval --prompt best.json --dataset test.yaml --metrics accuracy,mae,...`), `run.py` (`run --prompt best.json --dataset unlabeled.yaml --out preds/`), `export.py` (`export --run <dir> --id best --out p.json`), `validate_config.py` (cheap follow-up from `CLI_DESIGN.md` §8.5).
   - Keep `generate-configs` only as a debug helper (`--print-defaults`) that dumps commented YAML via existing emitter; it is not a prerequisite for `train`.
2. `pyproject.toml`: expose `promptmoo = "prompt_moo.cli.common:main"` (replace the single-`cli.py` entry proposed in `CLI_DESIGN.md` §6.2). Add `pyyaml` to `requirements.txt` for reading only (emission stays hand-rolled per §6.2).
3. Thin `AlgorithmCLIRunner` logic lives in `common.py` + `train.py` (load+strict-validate YAML, `dataset.setup()`, sizes/tasks filter, `AlgorithmBuilder` pools, `generator.build_algorithm`, `algo.train`, cleanup) — no per-algorithm subclasses.

**Files:** new `src/prompt_moo/cli/*.py`, `pyproject.toml`, `requirements.txt`, `README.md`/`QUICKSTART.md` (CLI section), `src/prompt_moo/cli_runner.py` + `src/prompt_moo/cli.py` + `src/prompt_moo/dataset_registry.py` + `src/prompt_moo/registery/*` — **do not create** (superseded; document why in PR description).

**Acceptance:** end-to-end `train → export best.json → eval → run` on BRIGHTER toy sizes with stubbed LLMs; unknown algo/param/dataset errors exit 2 with valid lists; `train` prints absolute output dir, `generate --print-defaults` prints absolute YAML path.

---

## Step 8 — Required/default matrix, validation/UX polish, tests + docs migration

**Context:** Required vs defaulted is explicit: LLM names + `api_key_name` + dataset source + tasks + `initial_prompt` are required (no stale `gpt-4o-mini`-style defaults); `outputs/<run.name>`, timeouts, retries, `max_tokens`, `verbosity`, pricing/budgets are defaulted/optional (`Parth 03Oct2025.md` ~01:14–01:18). Typos must fail fast with closest-match hints; YAML `algo_name` must match CLI selector; never silently fall back to DeepSeek (`CLI_DESIGN.md` §7).

**What to do:**
1. Encode `required=True` on the above keys in `ConfigParam` schema; ensure `validate()` rejects unknown keys, mismatched `algo_name`, unknown `llm.config_name`, unregistered dataset reference with actionable messages (`Did you mean ...?`).
2. Add/extend `tests/test_cli_config_generator.py` (all 8 algos, every param has comment/type/enum choices), new `tests/test_cli_runner.py` (stub LLMs + stub dataset: kwargs mapping, forced fields, `stop()` on failure, overwrite semantics), `tests/test_dataset_config.py` (file vs HF instantiation), `tests/test_prompt_artifact.py` (JSON round-trip + pointer), `tests/test_train_eval_split.py` (train never reads test).
3. Update `README.md` / `QUICKSTART.md` + `CLI_DESIGN.md` §8 follow-ups (sweep, resume, GEPA experimental flag, `validate-config`) to point at `cli/`; archive `CLI_DESIGN.html` as pitched snapshot (do not edit it further).

**Files:** `src/prompt_moo/config_generator.py`, `tests/*.py`, `README.md`, `QUICKSTART.md`, `CLI_DESIGN.md`.

**Acceptance:** `python -m pytest tests/ -q -m "not integration"` green; docs show the 4-command round-trip (`train → export → eval → run`) with copy-pasteable examples.

---

## Dependency map (why this order is safe)

```mermaid
flowchart TB
  S1[Morphic + AutoEnum] --> S2[LLM primitive]
  S2 --> S3[Dataset File vs HF]
  S3 --> S4[Algorithm 1-to-1 + 8 generators]
  S4 --> S5[Prompt JSON artifact]
  S5 --> S6[train/val vs eval vs infer split]
  S6 --> S7[cli/ train eval run export]
  S7 --> S8[required/default matrix + tests/docs]
```

Later boxes only consume earlier boxes' APIs; none rewrites them.
