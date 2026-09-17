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

# 5b. aggregation modes (auto = default spec-driven rule)
assert algo.aggregation_mode == "auto"
algo_vote = EmoPrompt(name="e_vote", task_llm=None, optimizer_llm=None,
                      batch_size=4, eval_every=1, tasks=tasks, num_steps=3,
                      aggregation_mode="majority_vote")
algo_vote._task_output_specs = {
    "coh": TaskOutputSpec.ordinal_int(min_val=1, max_val=5),
    "flu": TaskOutputSpec.float_range(min_val=0.0, max_val=1.0),
}
print("vote-all (continuous):", algo_vote._aggregate_task_values(
    "flu", [0.2, 0.6, 1.0]))
# all-distinct values -> deterministic first-seen winner.
assert algo_vote._aggregate_task_values("flu", [0.2, 0.6, 1.0]) == 0.2
algo_mean = EmoPrompt(name="e_mean", task_llm=None, optimizer_llm=None,
                      batch_size=4, eval_every=1, tasks=tasks, num_steps=3,
                      aggregation_mode="mean")
algo_mean._task_output_specs = {
    "coh": TaskOutputSpec.ordinal_int(min_val=1, max_val=5),
    "flu": TaskOutputSpec.float_range(min_val=0.0, max_val=1.0),
}
print("mean-all (discrete):", algo_mean._aggregate_task_values(
    "coh", [1, 2, 1, 3, 2, 1]))
assert abs(algo_mean._aggregate_task_values("coh", [1, 2, 1, 3, 2, 1])
           - 10 / 6) < 1e-9

# 6. sampler children + survivors
members = [
    EmoPromptPopulationMember(
        member_id=i, prompt_template=pt,
        performance_list=[MAE(value=0.5 - 0.1 * i), MAE(value=0.3 - 0.05 * i)],
    )
    for i in range(4)
]
sampler = EmoPromptSampler(p_mutate=0.5)
state4 = EmoPromptState(pop_size=4, sampler=sampler)
children = state4.sample_children(members, 3)
print("child specs:", [(s["decision"], len(s["prompts"])) for s in children])
assert len(children) == 3
for s in children:
    # parent_ids track the sampled parents: 1 for mutate, 2 for combine.
    assert "parent_ids" in s
    assert len(s["parent_ids"]) == len(s["prompts"])
    assert all(0 <= pid < len(members) for pid in s["parent_ids"])
print("parent ids:", [s["parent_ids"] for s in children])
survivors = state4.select_survivors(members + members[:2], 4)
print("survivors:", len(survivors))
assert len(survivors) == 4

# 7. NSGA-II crowding distance (per Pareto front)
from prompt_moo.algorithm.emoprompt import _crowding_distance_by_front
from prompt_moo.metrics import Accuracy
import numpy as np


def make_member(oid, obj0, obj1):
    return EmoPromptPopulationMember(
        member_id=oid, prompt_template=pt,
        performance_list=[Accuracy(value=obj0), Accuracy(value=obj1)],
    )


# Front 0: A(1,0), B(0,1), C(0.5,0.5) — C interior in both objectives.
# Front 1: D(0.2,0.2) dominated by C — single-member front -> inf.
# E is metricless -> 0.0.
pop = [
    make_member(0, 1.0, 0.0),  # A
    make_member(1, 0.0, 1.0),  # B
    make_member(2, 0.5, 0.5),  # C
    make_member(3, 0.2, 0.2),  # D
    EmoPromptPopulationMember(member_id=4, prompt_template=pt),  # E
]
state5 = EmoPromptState(pop_size=5)
ranks, crowding = state5.tournament_info(pop)
print("tournament ranks:", ranks, "crowding:", crowding)
assert ranks == [0, 0, 0, 1, 2], ranks
assert crowding == [float("inf"), float("inf"), 2.0, float("inf"), 0.0], crowding

# NSGA-II binary tournament: rank first, crowding only on equal ranks.
assert EmoPromptSampler._better_parent(2, 3, ranks, crowding) == 2  # rank 0 < 1
assert EmoPromptSampler._better_parent(2, 0, ranks, crowding) == 0  # inf > 2.0
tie = EmoPromptSampler._better_parent(0, 1, ranks, crowding)  # exact tie
print("tie-break winner:", tie)
assert tie in {0, 1}

dists = state5.crowding_distances(pop)
print("crowding:", dists)
assert dists[0] == float("inf"), dists
assert dists[1] == float("inf"), dists
assert abs(dists[2] - 2.0) < 1e-9, dists
assert dists[3] == float("inf"), dists
assert dists[4] == 0.0, dists

# State must agree (same shared helper).
state2 = EmoPromptState(pop_size=5)
state2.initialize_population(pop)
print("state crowding:", state2.population_crowding)
assert state2.population_crowding == [
    float("inf"), float("inf"), 2.0, float("inf"), 0.0,
]

# Hypervolume indicator lives on the state too (positive for a
# non-degenerate population; 0.0 for an empty one).
hv_val = state2.hypervolume(pop)
print("hypervolume:", hv_val)
assert hv_val > 0.0
assert state2.hypervolume([]) == 0.0

# Critical-front trimming uses crowding distance descending:
# n=2 -> front 0 trimmed to A, B (inf beats C=2.0).
surv2 = state5.select_survivors(pop, 2)
print("n=2 survivors:", [m.member_id for m in surv2])
assert {m.member_id for m in surv2} == {0, 1}
surv3 = state5.select_survivors(pop, 3)
print("n=3 survivors:", [m.member_id for m in surv3])
assert {m.member_id for m in surv3} == {0, 1, 2}

# Zero-span objective branch: obj0 constant -> interior gets 0.0 there.
Xz = np.array([[0.5, 0.0], [0.5, 0.5], [0.5, 1.0]])
cd = _crowding_distance_by_front(Xz, [[0, 1, 2]])
print("zero-span crowding:", cd)
assert cd == [float("inf"), 1.0, float("inf")], cd

print("\nALL SMOKE TESTS PASSED")
