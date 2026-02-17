import os 
import pandas as pd 
import numpy as np
from typing import Dict, List, Optional, Tuple, ClassVar 
from morphic import Typed, Registry 
from .data_structures import StepMetricResult, AlgoMetricSeries, ExptMetricReport, TaskMetricResult, StepMetricResult, StepMultiMetricResult
from .context_manager import ExptRunContext, SingleRunContext


class Analysis(Typed, Registry):
    _allow_subclass_override: ClassVar[bool] = True


####################### METRIC SUBCLASS #######################

class Metric(Analysis):
    """
    Base metric class.
    """
    name: str 
    def compute(self, y_true, y_pred) -> float:
        raise NotImplementedError

class Accuracy(Metric):
    """
    Accuracy metric.
    """
    name: str = "accuracy"
    def compute(self, y_true, y_pred) -> float:
        y_true =  np.array(y_true)
        y_pred = np.array(y_pred)

        if len(y_true) != len(y_pred):
            raise ValueError("y_true and y_pred must have the same length")

        if len(y_true) == 0:
            return 0.0

        return float((y_true == y_pred).mean())

class F1(Metric):
    name: str = "f1"
    average: str = "macro"

    def compute(self, y_true, y_pred) -> float:

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        mask = ~pd.isna(y_true) & ~pd.isna(y_pred)
        y_true = y_true[mask]
        y_pred = y_pred[mask]

        if len(y_true) == 0:
            return 0.0

        classes = np.unique(np.concatenate([y_true, y_pred]))
        f1_scores = []

        for cls in classes:
            tp = np.sum((y_true == cls) & (y_pred == cls))
            fp = np.sum((y_true != cls) & (y_pred == cls))
            fn = np.sum((y_true == cls) & (y_pred != cls))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

            if precision + recall == 0:
                f1 = 0.0
            else:
                f1 = 2 * precision * recall / (precision + recall)

            f1_scores.append(f1)

        return float(np.mean(f1_scores))

###################### VISUALIZATION SUBCLASS ##############################



class ExptEvaluator(Typed, Registry):
    _allow_subclass_override: ClassVar[bool] = True

    @staticmethod
    def compute_all_metrics(
        *,
        parquet_path: str,
        tasks: Tuple[str, ...],
        run_ctx: SingleRunContext,
        step: int,
        split: str,
    ) -> StepMultiMetricResult:
        """
        Compute accuracy and F1 for all tasks in a step.
        Returns a structured StepMultiMetricResult.
        """

        eval_df = pd.read_parquet(parquet_path)
        task_results : List[TaskMetricResult] = []

        accuracy_metric = Accuracy.of()
        f1_metric = F1.of()

        for t in tasks:
            gt = f"gt_{t}"
            pred = f"pred_{t}"
            
            if gt not in eval_df.columns or pred not in eval_df.columns:
                print(f"Either {gt} or {pred} not in Dataset. Available cols: \n{eval_df.columns}")

                task_results.append(
                    TaskMetricResult.of(
                        task_name=t,
                        accuracy=None,
                        f1=None,
                    )
                )

                continue

            y_true = eval_df[gt]
            y_pred = eval_df[pred]

            accuracy = accuracy_metric.compute(y_true, y_pred)
            f1 = f1_metric.compute(y_true, y_pred)
        
            task_results.append(
                TaskMetricResult.of(
                    task_name=t,
                    accuracy=accuracy,
                    f1=f1
                )
            )

        return StepMultiMetricResult.of(
            unique_id=run_ctx.unique_id,
            algo_name=run_ctx.algo_name,
            step=step,
            split=split,
            task_metrics=task_results,
        )

    @staticmethod
    def generate_single_run_df(
        *,
        run_ctx: SingleRunContext,
        split: str,
        k: int = 5,
    ) -> pd.DataFrame:
        base_dir = run_ctx.run_dir 
        tasks = tuple(run_ctx.dataset_config["task_output_formats"].keys())

        rows = []
        step_files: List[Tuple[int, str]] = []
        for fname in os.listdir(base_dir):
            if fname.startswith("eval_step_") and fname.endswith(".parquet"):
                step_num = int(
                    fname.replace("eval_step_", "").replace(".parquet", "")
                )
                step_files.append((step_num, fname))

        step_files.sort()
        
        for step_num, fname in step_files:
            if step_num % k != 0:
                continue

            path = os.path.join(base_dir, fname)
            
            step_result = ExptEvaluator.compute_all_metrics(
                parquet_path=path,
                tasks=tasks,
                run_ctx=run_ctx,
                step=step_num,
                split=split,
            )


            for task_metric in step_result.task_metrics:
                rows.append({
                    "unique_id": step_result.unique_id,
                    "algo_name": step_result.algo_name,
                    "step": step_result.step,
                    "split": step_result.split,
                    "task_name": task_metric.task_name,
                    "accuracy": task_metric.accuracy,
                    "f1": task_metric.f1,
                })

        return pd.DataFrame(rows)

if __name__ == "__main__":
    dir_path = "./outputs/1_t"
    dataset_config = {
        "prompt_prefix": "Evaluate the summary. Output JSON with the requested metric scores. Do NOT include reasoning or explanations. Each metric should contain a single integer. Formats like '4/5' or '4|5' are invalid.",
        "task_output_formats": {
            "fluency": "An integer between 1 to 5",                         # "1|2|3|4|5",
            "coherence": "An integer between 1 to 5",                       # "1|2|3|4|5",
            "relevance": "An integer between 1 to 5",                       # "1|2|3|4|5",
            "consistency": "An integer between 1 to 5",                     # "1|2|3|4|5",
        },
        "task_losses": {
            "fluency": "accuracy",
            "coherence": "accuracy",
            "relevance": "accuracy",
            "consistency": "accuracy",
        },
    }

    ctx = ExptRunContext.build(
        expt_dir=dir_path,
        dataset_configuration=dataset_config,
    )

    print(ctx.keys())

    gpo_results : pd.DataFrame = ExptEvaluator.generate_single_run_df(
        run_ctx=ctx['OPRO_220515'],
        split="test",
        k=5,
    )

    print(gpo_results)