import os 
import pandas as pd 
import numpy as np

import hvplot.pandas  # required for hvplot
import holoviews as hv
hv.extension("bokeh")

from typing import Dict, List, Optional, Tuple, ClassVar 
from morphic import Typed, Registry 

from .data_structures import TaskMetricResult, StepMultiMetricResult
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

class Visualizer(Analysis):
    _allow_subclass_override: ClassVar[bool] = True

    def render(self) -> None:
        raise NotImplementedError


class LinePlot(Visualizer):
    """
    Line plot for a SINGLE RUN.

    Expects DataFrame from:
        Evaluator.generate_single_run_df(...)
    """

    df: pd.DataFrame
    metric: str = "accuracy"
    metric_colors: Optional[Dict[str, str]] = None
    title: Optional[str] = None

    def render(self):

        if self.df.empty:
            raise ValueError("Provided DataFrame is empty")

        if self.metric not in {"accuracy", "f1"}:
            raise ValueError("metric must be 'accuracy' or 'f1'")

        plot = None
        tasks = self.df["task_name"].unique()

        for task in tasks:

            task_df = (
                self.df[self.df["task_name"] == task]
                .sort_values("step")
            )

            color = None
            if self.metric_colors:
                color = self.metric_colors.get(task)

            # Line (Curve)
            line = task_df.hvplot.line(
                x="step",
                y=self.metric,
                color=color,
                line_width=2,
                label=task.capitalize(),
            )

            # Markers (Scatter)
            markers = task_df.hvplot.scatter(
                x="step",
                y=self.metric,
                color=color,
                size=60,
            )

            combined = line * markers

            plot = combined if plot is None else (plot * combined)

        return plot.opts(
            title=self.title,
            width=600,
            height=420,
            xlabel="Step",
            ylabel=self.metric.capitalize(),
            ylim=(0, 1),
            legend_position="right",
        )

class HyperVolumePlot(Visualizer):
    """
    Hypervolume over tasks in 2D metric space.

    Each task = one point:
        (metric_x, metric_y)

    Hypervolume computed over N task-points.
    """

    df: pd.DataFrame
    metric_x: str = "accuracy"
    metric_y: str = "f1"
    reference_point: Tuple[float, float]
    title: Optional[str] = None

    # ============================================================
    # PUBLIC API
    # ============================================================

    def render(self):

        self._validate_inputs()

        task_points, hover_df = self._get_best_point_per_task()

        rect_overlay = self._build_rectangles(task_points)

        hv_value = self._compute_union_hypervolume(task_points)

        scatter = self._build_scatter(hover_df)
        ref_plot = self._build_reference_plot()
        hv_text = self._build_hv_text(hv_value)

        return (scatter * ref_plot * rect_overlay * hv_text).opts(
            width=600,
            height=500,
            xlabel=self.metric_x,
            ylabel=self.metric_y,
            xlim=(0, self.reference_point[0] * 1.05),
            ylim=(0, self.reference_point[1] * 1.05),
            title=self.title or "Task Hypervolume (Best per Task)",
        )

    # ============================================================
    # VALIDATION
    # ============================================================

    def _validate_inputs(self):
        if self.df.empty:
            raise ValueError("Empty DataFrame")

        if self.metric_x not in self.df.columns or self.metric_y not in self.df.columns:
            raise ValueError("Metric columns not found")

    # ============================================================
    # STEP 1 — BEST POINT PER TASK
    # ============================================================

    def _get_best_point_per_task(self):

        rx, ry = self.reference_point
        task_points = {}
        hover_rows = []

        for task, task_df in self.df.groupby("task_name"):

            points = task_df[[self.metric_x, self.metric_y]].values
            points = points[~np.isnan(points).any(axis=1)]

            if len(points) == 0:
                continue

            pareto = self._pareto_filter(points)

            best_point = self._select_best_rectangle_point(pareto, rx, ry)
            x, y = best_point

            match = task_df[
                (task_df[self.metric_x] == x) &
                (task_df[self.metric_y] == y)
            ].iloc[0]

            task_points[task] = (x, y)

            hover_rows.append({
                "task": task,
                "step": match["step"],
                "algo_name": match["algo_name"],
                self.metric_x: x,
                self.metric_y: y,
            })

        if not task_points:
            raise ValueError("No valid task points found")

        return task_points, pd.DataFrame(hover_rows)

    # ============================================================
    # PARETO FILTER
    # ============================================================

    def _pareto_filter(self, points: np.ndarray) -> np.ndarray:
        pareto = []

        for p in points:
            dominated = False
            for q in points:
                if np.all(q >= p) and np.any(q > p):
                    dominated = True
                    break
            if not dominated:
                pareto.append(p)

        return np.array(pareto)


    def _select_best_rectangle_point(self, pareto, rx, ry):

        if len(pareto) == 1:
            return pareto[0]

        areas = [(rx - x) * (ry - y) for x, y in pareto]
        best_idx = int(np.argmax(areas))
        return pareto[best_idx]

    def _build_rectangles(self, task_points):

        rx, ry = self.reference_point
        rectangles = []

        for x, y in task_points.values():
            rectangles.append(
                hv.Rectangles([(x, y, rx, ry)]).opts(
                    line_color="black",
                    fill_alpha=0.0,
                    line_width=2,
                )
            )

        overlay = rectangles[0]
        for r in rectangles[1:]:
            overlay = overlay * r

        return overlay


    def _compute_union_hypervolume(self, task_points):

        rx, ry = self.reference_point
        points = np.array(list(task_points.values()))

        pareto = self._pareto_filter(points)
        pareto = pareto[np.argsort(pareto[:, 0])]

        hv_value = 0.0
        prev_y = ry

        for x, y in reversed(pareto):
            width = rx - x
            height = prev_y - y
            hv_value += width * height
            prev_y = y

        return hv_value

    def _build_scatter(self, hover_df):

        return hv.Scatter(
            hover_df,
            kdims=[self.metric_x, self.metric_y],
            vdims=["task", "step", "algo_name"]
        ).opts(
            size=8,
            color="blue",
            tools=["hover"],
            hover_tooltips=[
                ("Task", "@task"),
                ("Step", "@step"),
                ("Algorithm", "@algo_name"),
                (self.metric_x.capitalize(), f"@{self.metric_x}{{0.000}}"),
                (self.metric_y.capitalize(), f"@{self.metric_y}{{0.000}}"),
            ],
        )

    def _build_reference_plot(self):

        return hv.Scatter([self.reference_point]).opts(
            color="red",
            size=10,
        )

    def _build_hv_text(self, hv_value):

        rx, ry = self.reference_point

        return hv.Text(
            rx * 0.05,
            ry * 0.05,
            f"Union Hypervolume = {hv_value:.4f}",
        )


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

    opro_results = ExptEvaluator.generate_single_run_df(
        run_ctx=ctx["OPRO_220515"],
        split="test",
        k=5,
    )

    # plot = LinePlot.of(
    #     df=opro_results,
    #     metric="f1",
    #     metric_colors={
    #         "fluency": "#2ca02c",
    #         "coherence": "#1f77b4",
    #         "relevance": "#9467bd",
    #         "consistency": "#ff7f0e",
    #     },
    #     title="OPRO - SummEval"
    # )

    # hv.save(plot.render(), "plot.html")
    # print("Saved plot to plot.html")

    plot = HyperVolumePlot.of(
        df=opro_results,
        metric_x="accuracy",
        metric_y="f1",
        reference_point=(1.0, 1.0),
    )

    hv.save(plot.render(), "plot.html")
    print("Saved plot to plot.html")

    # print(ctx.keys())
    # results = {}

    # for algo_id, expt_ctx in ctx.items():
    #     algo_id_result = ExptEvaluator.generate_single_run_df(
    #         run_ctx=expt_ctx,
    #         split="test",
    #         k=5,
    #     )
    #     results[algo_id] = algo_id_result

    # for algo_id, result in results.items():
    #     print(algo_id)
    #     print('#' * 35, f"{algo_id}", '#' * 35)
    #     print(result)
    #     print('\n')