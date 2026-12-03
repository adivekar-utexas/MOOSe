"""SummEval dataset definition and preparation."""

import ast
import os
from typing import ClassVar, Dict, List, Optional

import pandas as pd

from prompt_moose.data_input import Dataset
from prompt_moose.data_structures import Task
from prompt_moose.task_output_spec import TaskOutputSpec

# ---------------------------------------------------------------------------
# Hardcoded seed prompt population for EvoPrompt.
#
# Each entry maps task name -> per-task instruction text.  These seeds are
# only consumed by ``initialize_prompt_population`` when the dataset is
# SummEval and no explicit ``population`` is supplied.
# ---------------------------------------------------------------------------
_SUMMEVAL_SEED_PROMPT: List[Dict[str, str]] = [
    # 1. Default — matches `Task.task_instruction` exactly.
    {
        "fluency": "Rate from 1 to 5.",
        "relevance": "Rate from 1 to 5.",
        "coherence": "Rate from 1 to 5.",
        "consistency": "Rate from 1 to 5.",
    },
    # 2. Verbose / explicit — names the quality dimension per task.
    {
        "fluency": (
            "Evaluate the fluency and readability of the summary. "
            "Assign an integer from 1 to 5, where 1 is incomprehensible "
            "and 5 is polished prose."
        ),
        "relevance": (
            "Evaluate whether the summary captures the most important "
            "information from the source text. Assign an integer from 1 "
            "to 5, where 1 misses the main point and 5 is fully relevant."
        ),
        "coherence": (
            "Evaluate the logical structure and organization of the "
            "summary. Assign an integer from 1 to 5, where 1 is "
            "incoherent and 5 has clear, logical flow."
        ),
        "consistency": (
            "Evaluate whether the summary is factually consistent with "
            "the source text. Assign an integer from 1 to 5, where 1 has "
            "major contradictions and 5 is fully consistent."
        ),
    },
    # 3. Calibrated / severity-anchored — instructs the LLM to weigh
    #    strengths vs. flaws.
    {
        "fluency": (
            "Rate the fluency of the summary from 1 to 5. Consider any "
            "awkward phrasing, grammar errors, or unclear passages as "
            "flaws. A clean, easy-to-read summary merits a 5."
        ),
        "relevance": (
            "Rate the relevance of the summary from 1 to 5. A summary "
            "that omits key information from the source text or includes "
            "irrelevant content should be rated lower."
        ),
        "coherence": (
            "Rate the coherence of the summary from 1 to 5. A coherent "
            "summary presents ideas in a logical order with smooth "
            "transitions; an incoherent one jumps around or contradicts "
            "itself."
        ),
        "consistency": (
            "Rate the consistency of the summary with the source text "
            "from 1 to 5. Any factual contradiction with the source "
            "text should lower the score."
        ),
    },
    # 4. Short imperative — terse one-liner per task.
    {
        "fluency": "Score the fluency of the summary 1-5.",
        "relevance": "Score the relevance of the summary 1-5.",
        "coherence": "Score the coherence of the summary 1-5.",
        "consistency": "Score the consistency of the summary 1-5.",
    },
    # 5. Calibrator-first — explicitly asks for careful consideration.
    {
        "fluency": (
            "Carefully read the summary and consider its fluency. "
            "Output a single integer score between 1 and 5."
        ),
        "relevance": (
            "Carefully read both the source text and the summary, and "
            "consider how relevant the summary is. Output a single "
            "integer score between 1 and 5."
        ),
        "coherence": (
            "Carefully read the summary and consider how well-organized "
            "and logically structured it is. Output a single integer "
            "score between 1 and 5."
        ),
        "consistency": (
            "Carefully compare the summary against the source text and "
            "judge its factual consistency. Output a single integer "
            "score between 1 and 5."
        ),
    },
]


class SummEval(Dataset):
    dataset_name: ClassVar[str] = "SummEval"
    train_size: ClassVar[int] = 160
    test_size: ClassVar[int] = 480
    input_cols: ClassVar[List[str]] = ["machine_summary", "text"]
    gt_cols: ClassVar[List[str]] = ["fluency", "relevance", "coherence", "consistency"]
    base_file_path: ClassVar[str] = "./cleaned_df.csv"

    input_col_labels: ClassVar[dict] = {
        "machine_summary": "Summary",
        "text": "Source Text",
    }

    evaluation_directive: ClassVar[str] = """
You are a careful, calibrated evaluator. Your goal is to produce an accurate evaluation by following the Instructions below.

## Task
Evaluate the Summary given the Source Text using the Instructions below.
1. Consider every strength and flaw you find when making your evaluation.
2. Based on the number and severity of the strengths and flaws, assign a value.
""".strip()

    task_output_specs: ClassVar[dict] = {
        "fluency": TaskOutputSpec.ordinal_int(min_val=1, max_val=5),
        "relevance": TaskOutputSpec.ordinal_int(min_val=1, max_val=5),
        "coherence": TaskOutputSpec.ordinal_int(min_val=1, max_val=5),
        "consistency": TaskOutputSpec.ordinal_int(min_val=1, max_val=5),
    }

    task_output_formats: ClassVar[dict] = {
        "fluency": "1|2|3|4|5",
        "relevance": "1|2|3|4|5",
        "coherence": "1|2|3|4|5",
        "consistency": "1|2|3|4|5",
    }

    task_losses: ClassVar[dict] = {
        "fluency": "accuracy",
        "relevance": "accuracy",
        "coherence": "accuracy",
        "consistency": "accuracy",
    }

    prompt_prefix: ClassVar[str] = (
        "Evaluate the summary. Output JSON with the requested task scores. "
        "Do NOT include reasoning or explanations. "
        "Each task score should contain a single integer."
    )

    tasks: ClassVar[List[Task]] = [
        Task(
            task_name="fluency",
            task_description="Evaluate the fluency and readability of the summary",
            task_instruction="Rate from 1 to 5.",
            gt_col="fluency",
        ),
        Task(
            task_name="relevance",
            task_description="Evaluate whether the summary captures the most important information from the source text",
            task_instruction="Rate from 1 to 5.",
            gt_col="relevance",
        ),
        Task(
            task_name="coherence",
            task_description="Evaluate the logical structure and organization of the summary",
            task_instruction="Rate from 1 to 5.",
            gt_col="coherence",
        ),
        Task(
            task_name="consistency",
            task_description="Evaluate whether the summary is factually consistent with the source text",
            task_instruction="Rate from 1 to 5.",
            gt_col="consistency",
        ),
    ]

    def setup(self, base_dir: Optional[str] = None, force_download: bool = False):
        base_dir = base_dir or self.data_dir
        train_path = self.train_path(base_dir)
        test_path = self.test_path(base_dir)
        if not force_download and os.path.exists(train_path) and os.path.exists(test_path):
            print(f"SummEval: Reusing existing train/test splits in {base_dir}.")
            return

        ## Load data:
        df = pd.read_csv(
            os.path.join(base_dir, self.dataset_name, "cleaned_df.csv")
        )

        def parse_annotation(s):
            d = ast.literal_eval(s)
            return [d.get(col, None) for col in self.gt_cols]

        gt_values = df["expert_annotation"].apply(parse_annotation).tolist()
        gt_df = pd.DataFrame(gt_values, columns=self.gt_cols).apply(
            pd.to_numeric, errors="coerce"
        )

        df = pd.concat([df, gt_df], axis=1)

        cols_to_keep = self.input_cols + self.gt_cols
        df = df[cols_to_keep]

        df = df.sample(frac=1, random_state=self.seed).reset_index(drop=True)
        train_df = df.iloc[: self.train_size].reset_index(drop=True)
        test_df = df.iloc[
            self.train_size : self.train_size + self.test_size
        ].reset_index(drop=True)

        os.makedirs(os.path.join(base_dir, self.dataset_name), exist_ok=True)

        train_df.to_parquet(self.train_path(base_dir))
        test_df.to_parquet(self.test_path(base_dir))

        print(
            f"Saved train ({self.train_size}) and test ({self.test_size}) splits to {base_dir}/{self.dataset_name}."
        )
