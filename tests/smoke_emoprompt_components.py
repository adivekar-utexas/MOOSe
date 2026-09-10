"""Smoke test for EmoPrompt components (no LLM calls)."""
import sys

sys.path.insert(0, r"d:\promptMOOC\src")

from prompt_moo.algorithm.emoprompt import (
    EmoPrompt,
    EmoPromptOptimizer,
    EmoPromptSampler,
    EmoPromptState,
    EmoPromptPopulationMember,
)
from prompt_moo.data_structures import Task
from prompt_moo.metrics import MAE
from prompt_moo.prompt_optimizer import PromptOptimizer
from prompt_moo.prompt_template import PromptTemplate
from prompt_moo.task_output_spec import TaskOutputSpec

tasks = [
    Task(task_name="coh", task_description="coherence",
         task_instruction="Rate coherence", gt_col="coh"),
    Task(task_name="flu", task_description="fluency",
         task_instruction="Rate fluency", gt_col="flu"),
]
pt = PromptTemplate(skeleton="SKEL", instruction={"coh": "i1", "flu": "i2"}, tasks=tasks)

# 1. member construction + fitness
m = EmoPromptPopulationMember(
    member_id=0, prompt_template=pt,
    performance_list=[MAE(value=0.5), MAE(value=0.2)],
)
print("member fitness:", m.fitness_score)
assert abs(m.fitness_score - (-0.35)) < 1e-9, m.fitness_score

# 2. state bookkeeping mutation
state = EmoPromptState(pop_size=5)
state.initialize_population([m])
print("state pop:", len(state.population), "fronts:", state.fronts,
      "pareto:", state.pareto_front)
assert len(state.pareto_front) == 1

# 3. optimizer registry + meta prompts
spec = {"prompts": [pt], "decision": "mutate"}
opt = PromptOptimizer.of("emo_prompt")
print("optimizer:", type(opt).__name__)
assert isinstance(opt, EmoPromptOptimizer)
meta = opt.create_meta_prompt(gradients={}, current_prompt=pt, tasks=tasks,
                              child_spec=spec)
print("mutate meta starts:", meta[:80].replace("\n", " | "))
assert "variation of the" in meta
spec2 = {"prompts": [pt, pt], "decision": "combine"}
meta2 = opt.create_meta_prompt(gradients={}, current_prompt=pt, tasks=tasks,
                               child_spec=spec2)
print("combine meta starts:", meta2[:80].replace("\n", " | "))
assert "One prompt is:" in meta2

# 4. algorithm construction (num_steps required, steps synced)
algo = EmoPrompt(name="e", task_llm=None, optimizer_llm=None, batch_size=4,
                 eval_every=1, tasks=tasks, num_steps=3)
print("algo ok: steps =", algo.steps, "num_steps =", algo.num_steps,
      "pop_size =", algo.population_size)
assert algo.steps == 3 and algo.num_steps == 3 and algo.population_size == 5

# 5. aggregation helpers
algo._task_output_specs = {
    "coh": TaskOutputSpec.ordinal_int(min_val=1, max_val=5),
    "flu": TaskOutputSpec.float_range(min_val=0.0, max_val=1.0),
}
print("vote:", algo._aggregate_task_values("coh", [1, 2, 1, 3, 2, 1]))
assert algo._aggregate_task_values("coh", [1, 2, 1, 3, 2, 1]) == 1
print("tie (first-seen):", algo._aggregate_task_values("coh", [2, 1, 2, 1]))
assert algo._aggregate_task_values("coh", [2, 1, 2, 1]) == 2
print("mean:", algo._aggregate_task_values("flu", [0.2, 0.6, 1.0]))
assert abs(algo._aggregate_task_values("flu", [0.2, 0.6, 1.0]) - 0.6) < 1e-9

# 6. sampler children + survivors
members = [
    EmoPromptPopulationMember(
        member_id=i, prompt_template=pt,
        performance_list=[MAE(value=0.5 - 0.1 * i), MAE(value=0.3 - 0.05 * i)],
    )
    for i in range(4)
]
sampler = EmoPromptSampler(p_mutate=0.5)
children = sampler.sample_children(members, 3)
print("child specs:", [(s["decision"], len(s["prompts"])) for s in children])
assert len(children) == 3
survivors = sampler.select_survivors(members + members[:2], 4)
print("survivors:", len(survivors))
assert len(survivors) == 4

print("\nALL SMOKE TESTS PASSED")
