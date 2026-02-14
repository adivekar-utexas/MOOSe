import os 
import pandas as pd 
from typing import Dict, List, Tuple, ClassVar 
from morphic import Typed, Registry 
from data_structures import Task 
from context_manager import ExptRunContext
from sklearn.metrics import f1_score

class Analysis(Typed, Registry):
    _allow_subclass_override: ClassVar[bool] = True

    class Calculator(Typed, Registry):
        _allow_subclass_override: ClassVar[bool] = True

        @staticmethod 
        def compute_single_step_metric(
            *,
            parquet_path: str, 
            tasks: Tuple[str, ...],
            metric: str = "accuracy"
        ) -> Dict[str, float]:
            """
            Compute metric (accuracy or f1) for a single eval_step_*.parquet file.

            Returns:
                {
                    task_name: metric_value
                }
            """
            eval_df = pd.read_parquet(parquet_path)
            results: Dict[str, float] = {}
            for t in tasks:
                gt = f"gt_{t}"
                pred = f"pred_{t}"
                
                if gt not in eval_df.columns or pred not in eval_df.columns:
                    print(f"Column {gt} or {pred} not found in {parquet_path}")
                    results[t] = None
                    continue

                y_true = eval_df[gt]
                y_pred = eval_df[pred]
                
                if metric == "accuracy":
                    results[t] = (y_true == y_pred).mean()

                elif metric == "f1":
                    try: 
                        y_true_clean = y_true.astype(int)
                        y_pred_clean = y_pred.astype(int)
                        if len(y_true_clean) != len(y_pred_clean):
                            print(f"Length mismatch for {t}")
                            results[t] = None
                            continue
                        results[t] = f1_score(y_true_clean, y_pred_clean, average="macro", zero_division=0)
                    except Exception:
                        print(f"Failed to compute F1 score for {t}")
                        results[t] = None

                else:
                    raise ValueError(f"Unknown metric: {metric}\nSupported: accuracy, f1")
                
            return results 

        @staticmethod
        def compute_k_step_metric(
            *,
            expts: List["ExptRunContext"],
            k: int = 5,
            metric: str = "accuracy"
        ) -> Dict[
            str,
            Dict[str, Dict[str, Dict[int, float]]]
        ]:
            """
            Returns:
            {
                expt_dir: {
                    algo_name: {
                        task_name: {
                            step: metric_value
                        }
                    }
                }
            }
            """
             
            final_results: Dict[
                str,
                Dict[str, Dict[str, Dict[int, float]]]
            ] = {}

            for expt in expts:
                expt_results: Dict[str, Dict[str, Dict[int, float]]] = {}
                for algo_name, run_ctx, in expt.items():
                    base_dir = run_ctx.run_dir
                    tasks = tuple(run_ctx.dataset_config["task_output_formats"].keys())

                    algo_results: Dict[str, Dict[int, float]] = {
                        t : {} for t in tasks 
                    }

                    step_files = []

                    for fname in os.listdir(base_dir):
                        if fname.startswith("eval_step_") and fname.endswith(".parquet"):
                            step = int(
                                fname.replace("eval_step_", "").replace(".parquet", "")
                            )
                            step_files.append((step, fname))

                    step_files.sort()

                    for step, fname in step_files:
                        if step % k != 0:
                            continue

                        path = os.path.join(base_dir, fname)

                        step_metric = (
                            Analysis.Calculator.compute_single_step_metric(
                                parquet_path=path,
                                tasks=tasks,
                                metric=metric
                            )
                        )

                        for t in tasks:
                            algo_results[t][step] = step_metric[t]

                    expt_results[algo_name] = algo_results

                final_results[expt.expt_dir] = expt_results

            return final_results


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
        dataset=dataset_config,
    )

    # print(ctx.expt_dir)
    results = Analysis.Calculator.compute_k_step_metric(
        expts=[ctx],
        k=5,
        metric="f1",
    )
    print("\n=== K-Step Accuracy Results ===\n")
    for expt_dir, algo_dict in results.items():
        print(f"Experiment: {expt_dir}")
        for algo_name, task_dict in algo_dict.items():
            print(f"  Algorithm: {algo_name}")
            for task_name, step_dict in task_dict.items():
                print(f"    Task: {task_name}")
                print(f"      Steps: {step_dict}")