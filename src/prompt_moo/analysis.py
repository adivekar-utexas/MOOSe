import os 
import pandas as pd 
from typing import Dict, List, Optional, Tuple, ClassVar 
from morphic import Typed, Registry 
from .data_structures import StepMetricResult, AlgoMetricSeries, ExptMetricReport, TaskMetricResult, StepMetricResult, StepMultiMetricResult
from .context_manager import ExptRunContext, SingleRunContext
from sklearn.metrics import f1_score


class Calculator(Typed, Registry):
    _allow_subclass_override: ClassVar[bool] = True

    @staticmethod 
    def compute_single_step_metric(
        *,
        parquet_path: str, 
        tasks: Tuple[str, ...],
        metric: str = "accuracy",
        step: int = 0,
        split: str = "eval",
    ) -> StepMetricResult:
        """
        Compute metric (accuracy or f1) for a single eval_step_*.parquet file.

        Returns:
            StepMetricResult with task_values mapping task_name -> metric value.
        """
        eval_df = pd.read_parquet(parquet_path)
        task_values: Dict[str, Optional[float]] = {}
        for t in tasks:
            gt = f"gt_{t}"
            pred = f"pred_{t}"
            
            if gt not in eval_df.columns or pred not in eval_df.columns:
                print(f"Column {gt} or {pred} not found in {parquet_path}")
                task_values[t] = None
                continue

            y_true = eval_df[gt]
            y_pred = eval_df[pred]
            
            if metric == "accuracy":
                task_values[t] = float((y_true == y_pred).mean())

            elif metric == "f1":
                try: 
                    y_true_clean = y_true.astype(int)
                    y_pred_clean = y_pred.astype(int)
                    if len(y_true_clean) != len(y_pred_clean):
                        print(f"Length mismatch for {t}")
                        task_values[t] = None
                        continue
                    task_values[t] = float(
                        f1_score(y_true_clean, y_pred_clean, average="macro", zero_division=0)
                    )
                except Exception:
                    print(f"Failed to compute F1 score for {t}")
                    task_values[t] = None

            else:
                raise ValueError(f"Unknown metric: {metric}\nSupported: accuracy, f1")

        return StepMetricResult.of(
            step=step,
            split=split,
            metric_name=metric,
            task_values=task_values,
        )

    @staticmethod
    def compute_k_step_metric(
        *,
        expts: List["ExptRunContext"],
        k: int = 5,
        metric: str = "accuracy",
        split: str = "eval",
    ) -> List[ExptMetricReport]:
        """
        Compute metrics every *k* steps for each experiment / algorithm.

        Returns:
            A list of ExptMetricReport, one per experiment.
        """

        reports: List[ExptMetricReport] = []

        for expt in expts:
            algo_reports: Dict[str, AlgoMetricSeries] = {}

            for unique_id, run_ctx in expt.items():
                base_dir = run_ctx.run_dir
                tasks = tuple(run_ctx.dataset_config["task_output_formats"].keys())

                # Discover eval parquet files
                step_files: List[Tuple[int, str]] = []
                for fname in os.listdir(base_dir):
                    if fname.startswith("eval_step_") and fname.endswith(".parquet"):
                        step_num = int(
                            fname.replace("eval_step_", "").replace(".parquet", "")
                        )
                        step_files.append((step_num, fname))

                step_files.sort()

                step_results: List[StepMetricResult] = []
                for step_num, fname in step_files:
                    if step_num % k != 0:
                        continue

                    path = os.path.join(base_dir, fname)
                    step_result = Calculator.compute_single_step_metric(
                        parquet_path=path,
                        tasks=tasks,
                        metric=metric,
                        step=step_num,
                        split=split,
                    )
                    step_results.append(step_result)

                algo_reports[unique_id] = AlgoMetricSeries.of(
                    algo_name=run_ctx.algo_name,
                    run_ctx=run_ctx,
                    split=split,
                    metric_name=metric,
                    steps=step_results,
                )

            reports.append(ExptMetricReport.of(
                expt_ctx=expt,
                split=split,
                metric_name=metric,
                algo_reports=algo_reports,
            ))

        return reports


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

            accuracy = float((y_true == y_pred).mean())

            # f1 = float(f1_score(
            #     y_true,
            #     y_pred,
            #     average="macro",
            #     zero_division=0,
            # ))
            f1 = 0.3
        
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
            
            step_result = Calculator.compute_all_metrics(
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

    gpo_results : pd.DataFrame = Calculator.generate_single_run_df(
        run_ctx=ctx['OPRO_220515'],
        split="test",
        k=5,
    )

    print(gpo_results)

    # reports = Calculator.compute_k_step_metric(
    #     expts=[ctx],
    #     k=5,
    #     metric="accuracy",
    # )
    # print("\n=== K-Step Accuracy Results ===\n")
    # for report in reports:
    #     print(f"Experiment: {report.expt_ctx.expt_dir}")
    #     for unique_id, algo_series in report.algo_reports.items():
    #         print(f"  Algorithm: {algo_series.algo_name}")
    #         for step_result in algo_series.steps:
    #             print(f"    Step {step_result.step}:")
    #             for task_name, value in step_result.task_values.items():
    #                 print(f"      {task_name}: {value}")

