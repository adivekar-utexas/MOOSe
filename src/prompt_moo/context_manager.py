import os, re, json
from typing import Dict, List, Optional, Union, Any, ClassVar
from pydantic import BaseModel, Field, conint 
from morphic import Typed, Registry
from data_structures import Task 
from data_input import Dataset

class SingleRunContext(Typed, Registry):
    """
    Full execution context for a single algorithm run
    """

    _allow_subclass_override: ClassVar[bool] = True

    algo_name: str 
    run_dir: str 

    dataset_config: Dict[str, Any]

    prompts_dir: str 
    logs_path: str 
    summary_path: str 

    @classmethod
    def produce(
        cls,
        *,
        run_dir: str,
        dataset_con: Dict[str, Any]
    ) -> "SingleRunContext":

        run_directory = os.path.abspath(run_dir)
        algo_name = os.path.basename(run_directory).split("_")[0]

        dataset_config = dataset_con 

        return cls.of(
            algo_name=algo_name,
            run_dir=run_directory,
            dataset_config=dataset_config,
            prompts_dir=os.path.join(run_directory, "prompts"),
            logs_path=os.path.join(run_directory, "run_logs.parquet"),
            summary_path=os.path.join(run_directory, "run_summary.json"),
        )

    
        # ---------------------------------------------------------
    # Filesystem checks
    # ---------------------------------------------------------
    def has_prompts(self) -> bool:
        return os.path.isdir(self.prompts_dir)

    def has_logs(self) -> bool:
        return os.path.exists(self.logs_path)

    def has_summary(self) -> bool:
        return os.path.exists(self.summary_path)

    # ---------------------------------------------------------
    # Run Status
    # ---------------------------------------------------------
    def load_summary(self) -> Optional[Dict[str, Any]]:
        if self.has_summary():
            with open(self.summary_path, "r") as f:
                return json.load(f)
        return None

    def status(self) -> str:
        """
        Returns:
            'completed', 'running', 'not_started', or 'error'
        """
        summary = self.load_summary()

        if summary and summary.get("status") == "completed":
            return "completed"

        if self.has_logs():
            return "running"

        if self.has_prompts():
            return "initialized"

        return "not_started"
    

class ExptRunContext(Typed, Registry):
    """
    Container Mapping: 
        algo_name -> SingleRunContext
    """

    _allow_subclass_override: ClassVar[bool] = True
    expt_dir: str
    dataset_config: Dict[str, Any]
    runs: Dict[str, SingleRunContext]

    @classmethod 
    def build(
        cls, 
        *,
        expt_dir: str,
        dataset: Dict[str, Any]
    ) -> "ExptRunContext": 

        expt_dir = os.path.abspath(expt_dir)
        dataset_config = dataset 

        runs : Dict[str, SingleRunContext] = {} 
        if os.path.isdir(expt_dir):
            for item in os.listdir(expt_dir):
                run_dir = os.path.join(expt_dir, item)

                if os.path.isdir(run_dir):
                    ctx = SingleRunContext.produce(
                        run_dir=run_dir,
                        dataset_con=dataset_config,
                    )
                    runs[ctx.algo_name] = ctx

        else:
            print(f"{expt_dir} - Not found!")
        
        return cls.of(
            expt_dir=expt_dir,
            dataset_config=dataset_config,
            runs=runs,
        )

    # Dict-like behavior
    def __getitem__(self, key: str) -> SingleRunContext:
        return self.runs[key]

    def __contains__(self, key: str) -> bool:
        return key in self.runs

    def keys(self):
        return self.runs.keys()

    def values(self):
        return self.runs.values()

    def items(self):
        return self.runs.items()

    def __len__(self):
        return len(self.runs)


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

    print(ctx.expt_dir)
