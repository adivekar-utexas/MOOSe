<!-- 0299de5c-0072-4fb5-9cab-186de892e365 463bc58f-700e-4145-b2f2-519ef345af0f -->
# Multi-Objective Prompt Optimization Framework Refactor

## Deep Analysis of Current Implementation

### Critical Issues Identified

**1. Violated Morphic Patterns**

- Current code doesn't properly use `Registry` pattern - classes like `LossFunction`, `PromptAlgorithm` have `aliases` but don't leverage hierarchical factory methods
- `Typed` is used but without proper immutability where needed (e.g., `Task` should be immutable via `Typed`, not `MutableTyped`)
- No proper separation between data containers (immutable) and transformers (computational logic)

**2. Monolithic Algorithm Implementation**

- `OPRO.train()` (lines 44-196 in `algo.py`) does everything: prediction, loss computation, gradient computation, optimization
- Violates single responsibility principle - impossible to swap components or reuse across algorithms
- Hard-coded logic for multitask handling - no flexibility for different strategies

**3. Incorrect Abstractions**

- `LossFunction.compute_reflection()` mixes two concerns: computing numeric loss AND generating textual feedback
- `TextGradsComputer.compute_gradients()` takes reflections directly instead of feedback objects
- `PromptOptimizer.optimize()` is not a proper transformer - mixes parsing with optimization logic
- No separation between data flow and control flow

**4. Missing Concurrency**

- `OpenRouterLLM.call_llm_batch()` uses custom `RestrictedConcurrencyThreadPoolExecutor` instead of Concurry workers
- No proper rate limiting with `LimitSet` - custom semaphore-based approach
- Sequential processing where parallelization would help (loss computation, gradient computation)
- No retry mechanisms for failed LLM calls

**5. Incorrect Terminology**

- Uses "epochs" but means "steps" (one pass through a batch, not full dataset)
- Confuses "reflections" with "textual feedback" and "gradients"
- "TextGradients" is a misnomer - should be separate concepts for feedback and gradients

**6. Data Structure Issues**

- `PromptPrediction` mixes input, output, and methods - should be immutable data only
- `TextualFeedback` is a Typed object but has methods - should be pure data
- No proper batch representation - lists are passed around without structure
- Missing key abstractions: `Batch`, `PredictionResult`, `NumericFeedback`, `TextualFeedback`, `TextGradient`

**7. No Observability**

- No logging of intermediate steps
- No way to analyze what happened during optimization
- No storage of prompts, predictions, losses, gradients
- Critical for research but completely missing

**8. Dataset Handling**

- `Dataset.head(10)` hard-coded in OPRO - should be configurable batch sampling
- No shuffling between steps
- No train/val/test split handling
- `data_input.py` has registry but `expt/dataset.py` re-implements - inconsistent

## Architecture Design

### Core Principles

1. **Separation of Concerns**: Data objects (immutable) vs. Transformers (computational)
2. **Registry Pattern**: All components use Morphic Registry for extensibility
3. **Typed Pattern**: Immutable data with Pydantic validation
4. **Worker Pools**: Concurry workers with LimitSet for all LLM calls
5. **Pipeline Architecture**: Clean 4-step loop with pluggable components
6. **Observability First**: Every operation logged to structured output

### Component Hierarchy

#### 1. Data Objects (Immutable - use `Typed`)

```python
# Core data containers - all immutable
class Task(Typed):  # NOT MutableTyped
    task_name: str
    task_description: str
    task_instruction: str

class DatasetSample(Typed):
    """Single sample from dataset"""
    sample_id: str
    inputs: Dict[str, Any]  # pred_cols
    ground_truths: Dict[str, Any]  # gt_cols

class Batch(Typed):
    """Collection of samples for one step"""
    step: int
    samples: List[DatasetSample]
    
class PredictionResult(Typed):
    """LLM prediction for one sample"""
    sample_id: str
    task_outputs: Dict[str, Any]  # {task_name: predicted_value}
    raw_response: str
    
class NumericFeedback(Typed):
    """Numeric loss/score for evaluation"""
    task_name: str
    metric_name: str  # "accuracy", "f1", "lce"
    value: float
    optimization_direction: Literal["maximize", "minimize"]
    
class TextualFeedback(Typed):
    """Textual description of errors/issues"""
    task_name: str
    feedback_text: str
    aggregated_from_samples: List[str]  # sample_ids
    
class TextGradient(Typed):
    """Suggested improvement direction for prompt"""
    task_name: str
    gradient_text: str
    based_on_feedbacks: List[str]  # IDs of feedbacks
    
class PromptTemplate(Typed, Registry):  # Keep as is, already good
    ...
```

#### 2. LLM Infrastructure (Worker Pools)

```python
from concurry import Worker, LimitSet, RateLimit, CallLimit

class LLMWorker(Worker, Registry):
    """Base LLM worker with Concurry integration"""
    aliases: List[str]
    model_name: str
    api_key: str
    temperature: float
    max_retries: int
    
    def __init__(self, model_name: str, api_key: str, temperature: float = 0.7):
        # Store config, don't create clients yet
        self.model_name = model_name
        self.api_key = api_key
        self.temperature = temperature
    
    @abstractmethod
    def call_llm(self, prompt: str) -> str:
        """Single LLM call - implemented by subclasses"""
        pass

class OpenRouterLLMWorker(LLMWorker):
    """OpenRouter implementation"""
    aliases = ["openrouter", "open-router"]
    
    def call_llm(self, prompt: str) -> str:
        # Use litellm with self.limits.acquire()
        with self.limits.acquire(requested={
            "input_tokens": estimate_tokens(prompt),
            "output_tokens": 2000  # max estimate
        }) as acq:
            response = litellm.completion(
                model=f"openrouter/{self.model_name}",
                messages=[{"role": "user", "content": prompt}],
                api_key=self.api_key,
                temperature=self.temperature
            )
            acq.update(usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens
            })
            return response.choices[0].message.content

# Factory class that creates worker pool
class LLMWorkerPool(Typed):
    """Manages a pool of LLM workers with specific configuration"""
    name: str  # Descriptive name like "task_llm", "optimizer_llm"
    worker_class: str  # "openrouter"
    model_name: str
    api_key: str
    max_workers: int = 100
    calls_per_minute: int = 1000
    input_tokens_per_minute: int = 100_000
    output_tokens_per_minute: int = 10_000
    temperature: float = 0.7
    
    # Prompts specific to this LLM's role
    prompts: Dict[str, str] = {}  # e.g., {"task_prediction": "...", "reflection": "..."}
    
    def __post_init__(self):
        # Create LimitSet
        limits = LimitSet(
            limits=[
                CallLimit(window_seconds=60, capacity=self.calls_per_minute),
                RateLimit(key="input_tokens", window_seconds=60, 
                         capacity=self.input_tokens_per_minute),
                RateLimit(key="output_tokens", window_seconds=60,
                         capacity=self.output_tokens_per_minute)
            ],
            shared=True,
            mode="thread"
        )
        
        # Create worker pool
        self._pool = LLMWorker.get_subclass(self.worker_class).options(
            mode="thread",
            max_workers=self.max_workers,
            limits=limits,
            num_retries=3,
            retry_on=[Exception]
        ).init(
            model_name=self.model_name,
            api_key=self.api_key,
            temperature=self.temperature
        )
    
    def call_batch(self, prompts: List[str]) -> List[str]:
        """Call LLM on batch of prompts in parallel"""
        futures = [self._pool.call_llm(p) for p in prompts]
        return [f.result() for f in futures]
    
    def get_prompt(self, key: str, **kwargs) -> str:
        """Get a prompt template and format it with kwargs"""
        if key not in self.prompts:
            raise KeyError(f"Prompt '{key}' not found in {self.name} prompts")
        return self.prompts[key].format(**kwargs)
    
    def stop(self):
        self._pool.stop()
```

#### 3. Task Predictor (Step 1)

```python
class TaskPredictor(Typed, Registry, ABC):
    """Transforms dataset samples into predictions"""
    
    @abstractmethod
    def predict(
        self,
        batch: Batch,
        prompt_template: PromptTemplate,
        llm_pool: LLMWorkerPool,
        **kwargs  # For algorithm-specific context
    ) -> List[PredictionResult]:
        """Generate predictions for batch"""
        pass

class StandardTaskPredictor(TaskPredictor):
    """Standard implementation: format prompts and call LLM"""
    aliases = ["standard", "default"]
    
    def predict(self, batch, prompt_template, llm_pool, **kwargs):
        # Build prompts for each sample
        prompts = []
        for sample in batch.samples:
            prompt = prompt_template.to_str() + "\n\n"
            prompt += "## Sample Point\n"
            for col, val in sample.inputs.items():
                prompt += f"{col}: {val}\n"
            prompts.append(prompt)
        
        # Parallel LLM calls
        responses = llm_pool.call_batch(prompts)
        
        # Parse responses into PredictionResult
        results = []
        for sample, response in zip(batch.samples, responses):
            outputs = self._parse_json_response(response)
            results.append(PredictionResult(
                sample_id=sample.sample_id,
                task_outputs=outputs,
                raw_response=response
            ))
        return results
```

#### 4. Loss Computer (Step 2)

```python
class LossComputer(Typed, Registry, ABC):
    """Transforms predictions into feedback (numeric and/or textual)"""
    
    @abstractmethod
    def compute(
        self,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        tasks: List[Task],
        llm_pool: Optional[LLMWorkerPool],
        batch_size: int,
        **kwargs
    ) -> Dict[Union[str, Tuple[str, ...]], List[Union[NumericFeedback, TextualFeedback]]]:
        """
        Compute feedback for predictions.
        
        Returns dict with:
  - Keys: task_name (str) or combined tasks (tuple of sorted task names)
  - Values: List of feedback objects (numeric or textual)
        """
        pass

class TaskLevelLossComputer(LossComputer):
    """Compute losses independently per task"""
    aliases = ["task-level", "independent"]
    
    def compute(self, predictions, ground_truths, tasks, llm_pool, batch_size, **kwargs):
        result = {}
        
        for task in tasks:
            # Get task-specific loss function from kwargs
            loss_fn_config = kwargs.get("loss_functions", {})[task.task_name]
            
            # Batch predictions for this task
            task_batches = self._batch_predictions(
                predictions, ground_truths, task, batch_size
            )
            
            feedbacks = []
            for batch in task_batches:
                # Compute numeric loss
                numeric = self._compute_numeric_loss(
                    batch, task, loss_fn_config
                )
                feedbacks.append(numeric)
                
                # Optionally compute textual feedback via LLM
                if llm_pool is not None and loss_fn_config.get("use_textual"):
                    textual = self._compute_textual_feedback(
                        batch, task, loss_fn_config, llm_pool
                    )
                    feedbacks.append(textual)
            
            result[task.task_name] = feedbacks
        
        return result

class CrossTaskLossComputer(LossComputer):
    """Compute losses across multiple tasks jointly"""
    aliases = ["cross-task", "joint"]
    
    def compute(self, predictions, ground_truths, tasks, llm_pool, batch_size, **kwargs):
        # Combine tasks, use tuple as key
        task_names = tuple(sorted(t.task_name for t in tasks))
        
        # Compute joint feedback
        feedbacks = self._compute_joint_feedback(
            predictions, ground_truths, tasks, llm_pool, batch_size
        )
        
        return {task_names: feedbacks}

class OPROLossComputer(LossComputer):
    """OPRO-specific: only numeric losses, no textual feedback"""
    aliases = ["opro"]
    
    def compute(self, predictions, ground_truths, tasks, llm_pool, batch_size, **kwargs):
        # Assert no textual feedback requested
        assert llm_pool is None, "OPRO does not use textual feedback"
        
        result = {}
        for task in tasks:
            loss_fn = kwargs["loss_functions"][task.task_name]
            numeric = self._compute_numeric_loss_all(
                predictions, ground_truths, task, loss_fn
            )
            result[task.task_name] = [numeric]
        
        return result
```

#### 5. Gradient Computer (Step 3)

```python
class GradientComputer(Typed, Registry, ABC):
    """Transforms feedback into text gradients"""
    
    @abstractmethod
    def compute(
        self,
        feedbacks: Dict[Union[str, Tuple[str, ...]], List[Union[NumericFeedback, TextualFeedback]]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        batch_size: int,
        **kwargs
    ) -> Dict[Union[str, Tuple[str, ...]], List[TextGradient]]:
        """
        Compute text gradients from feedbacks.
        
        Returns dict with:
  - Keys: task_name or combined task tuple
  - Values: List of TextGradient objects
        """
        pass

class StandardGradientComputer(GradientComputer):
    """Standard: Use LLM to generate improvement suggestions"""
    aliases = ["standard", "default"]
    
    def compute(self, feedbacks, prompt_template, tasks, llm_pool, batch_size, **kwargs):
        result = {}
        
        for task_key, feedback_list in feedbacks.items():
            # Batch feedbacks for gradient computation
            feedback_batches = self._batch_feedbacks(feedback_list, batch_size)
            
            gradients = []
            for fb_batch in feedback_batches:
                # Build gradient prompt
                grad_prompt = self._build_gradient_prompt(
                    fb_batch, task_key, prompt_template, tasks
                )
                
                # Call LLM
                response = llm_pool.call_batch([grad_prompt])[0]
                
                # Parse into TextGradient
                gradient = TextGradient(
                    task_name=task_key if isinstance(task_key, str) else "|".join(task_key),
                    gradient_text=response,
                    based_on_feedbacks=[fb.sample_id if hasattr(fb, 'sample_id') else str(fb) for fb in fb_batch]
                )
                gradients.append(gradient)
            
            result[task_key] = gradients
        
        return result

class OPROGradientComputer(GradientComputer):
    """OPRO: No gradients, just pass through numeric scores"""
    aliases = ["opro"]
    
    def compute(self, feedbacks, prompt_template, tasks, llm_pool, batch_size, **kwargs):
        # OPRO doesn't use text gradients
        # Just convert numeric feedbacks to a summary format
        result = {}
        for task_key, feedback_list in feedbacks.items():
            # Create summary gradient from numeric scores
            scores = [fb.value for fb in feedback_list if isinstance(fb, NumericFeedback)]
            avg_score = sum(scores) / len(scores)
            
            gradient = TextGradient(
                task_name=task_key,
                gradient_text=f"Average score: {avg_score:.4f}",
                based_on_feedbacks=[]
            )
            result[task_key] = [gradient]
        
        return result
```

#### 6. Prompt Optimizer (Step 4)

```python
class PromptOptimizer(Typed, Registry, ABC):
    """Transforms gradients into updated prompt"""
    
    @abstractmethod
    def optimize(
        self,
        gradients: Dict[Union[str, Tuple[str, ...]], List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        **kwargs
    ) -> PromptTemplate:
        """Generate new prompt from gradients"""
        pass

class LLMBasedOptimizer(PromptOptimizer):
    """Use LLM to generate improved prompt"""
    aliases = ["llm-based", "meta-prompt"]
    
    def optimize(self, gradients, current_prompt, tasks, llm_pool, **kwargs):
        # Build meta-prompt
        meta_prompt = self._build_meta_prompt(gradients, current_prompt, tasks)
        
        # Call optimizer LLM
        response = llm_pool.call_batch([meta_prompt])[0]
        
        # Parse response into new prompt
        new_instructions = self._parse_instructions(response, tasks)
        
        # Update tasks with new instructions
        updated_tasks = []
        for task in tasks:
            if task.task_name in new_instructions:
                updated_tasks.append(Task(
                    task_name=task.task_name,
                    task_description=task.task_description,
                    task_instruction=new_instructions[task.task_name]
                ))
            else:
                updated_tasks.append(task)
        
        # Create new prompt template
        return PromptTemplate.of(
            "multi",
            skeleton=current_prompt.skeleton,
            instruction=new_instructions,
            tasks=updated_tasks
        )

class OPROOptimizer(PromptOptimizer):
    """OPRO-specific: Use top-k trajectory"""
    aliases = ["opro"]
    
    def optimize(self, gradients, current_prompt, tasks, llm_pool, **kwargs):
        # Get trajectory from kwargs
        trajectory = kwargs.get("trajectory")
        
        # Build meta-prompt with top-k
        top_k_str = trajectory.get_top_k_str() if trajectory else ""
        
        meta_prompt = f"""
Generate improved instructions in JSON format, based on the previous performances:

{top_k_str}

Task names: {', '.join(t.task_name for t in tasks)}

Return JSON:
{{
  "instructions": {{
    "task1": "improved instruction",
    "task2": "improved instruction",
    ...
  }}
}}
"""
        
        response = llm_pool.call_batch([meta_prompt])[0]
        new_instructions = self._parse_json(response)["instructions"]
        
        # Create updated prompt
        updated_tasks = [
            Task(
                task_name=task.task_name,
                task_description=task.task_description,
                task_instruction=new_instructions.get(task.task_name, task.task_instruction)
            )
            for task in tasks
        ]
        
        return PromptTemplate.of(
            "multi",
            skeleton=current_prompt.skeleton,
            instruction=new_instructions,
            tasks=updated_tasks
        )
```

#### 7. Main Algorithm Loop

```python
class PromptAlgorithm(Typed, Registry, ABC):
    """Base class for prompt optimization algorithms"""
    
    # Core components (configured via Registry keys)
    task_predictor: str = "standard"
    loss_computer: str
    gradient_computer: str
    prompt_optimizer: str
    
    # LLM pools (configured as LLMWorkerPool objects)
    task_llm: LLMWorkerPool
    optimizer_llm: LLMWorkerPool
    loss_llm: Optional[LLMWorkerPool] = None
    
    # Training hyperparameters
    steps: int
    batch_size: int
    loss_batch_size: int = 25
    gradient_batch_size: int = 2
    eval_every: int = 1
    
    # Tasks
    tasks: List[Task]
    
    def train(
        self,
        dataset: Dataset,
        initial_prompt: PromptTemplate,
        output_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """Main training loop"""
        
        # Setup observability
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        if output_dir is None:
            output_dir = f"outputs/{run_id}"
        os.makedirs(output_dir, exist_ok=True)
        
        observer = ObservabilityManager(output_dir)
        observer.log_config({
            "algorithm": self.__class__.__name__,
            "task_predictor": self.task_predictor,
            "loss_computer": self.loss_computer,
            "gradient_computer": self.gradient_computer,
            "prompt_optimizer": self.prompt_optimizer,
            "steps": self.steps,
            "batch_size": self.batch_size,
            "tasks": [t.model_dump() for t in self.tasks],
            "initial_prompt": initial_prompt.to_str()
        })
        
        # Get component instances
        predictor = TaskPredictor.of(self.task_predictor)
        loss_comp = LossComputer.of(self.loss_computer)
        grad_comp = GradientComputer.of(self.gradient_computer)
        optimizer = PromptOptimizer.of(self.prompt_optimizer)
        
        current_prompt = initial_prompt
        train_data = dataset.train()
        
        for step in range(self.steps):
            observer.log_step_start(step)
            
            # Sample batch
            batch = self._sample_batch(train_data, step)
            observer.log_batch(batch)
            
            # Step 1: Predict
            predictions = predictor.predict(
                batch, current_prompt, self.task_llm,
                **self._get_algorithm_context(step)
            )
            observer.log_predictions(predictions)
            
            # Step 2: Compute losses/feedback
            feedbacks = loss_comp.compute(
                predictions, batch.samples, self.tasks,
                self.loss_llm, self.loss_batch_size,
                **self._get_algorithm_context(step)
            )
            observer.log_feedbacks(feedbacks)
            
            # Step 3: Compute gradients
            gradients = grad_comp.compute(
                feedbacks, current_prompt, self.tasks,
                self.optimizer_llm, self.gradient_batch_size,
                **self._get_algorithm_context(step)
            )
            observer.log_gradients(gradients)
            
            # Step 4: Optimize prompt
            new_prompt = optimizer.optimize(
                gradients, current_prompt, self.tasks,
                self.optimizer_llm,
                **self._get_algorithm_context(step)
            )
            observer.log_prompt_update(current_prompt, new_prompt)
            
            # Update algorithm state
            self._update_state(step, feedbacks, gradients, new_prompt)
            current_prompt = new_prompt
            
            # Evaluate if needed
            if step % self.eval_every == 0 or step == self.steps - 1:
                eval_results = self.evaluate(dataset, current_prompt)
                observer.log_evaluation(step, eval_results)
            
            observer.log_step_end(step)
        
        # Finalize
        observer.finalize()
        
        return {
            "final_prompt": current_prompt,
            "output_dir": output_dir,
            "run_id": run_id
        }
    
    @abstractmethod
    def _get_algorithm_context(self, step: int) -> Dict[str, Any]:
        """Get algorithm-specific context for components"""
        pass
    
    @abstractmethod
    def _update_state(self, step, feedbacks, gradients, new_prompt):
        """Update algorithm-specific state"""
        pass
    
    def _sample_batch(self, data: pd.DataFrame, step: int) -> Batch:
        """Sample batch from dataset"""
        # Shuffle with step as seed
        shuffled = data.sample(frac=1, random_state=step).reset_index(drop=True)
        batch_data = shuffled.head(self.batch_size)
        
        samples = []
        for idx, row in batch_data.iterrows():
            samples.append(DatasetSample(
                sample_id=f"step{step}_sample{idx}",
                inputs={col: row[col] for col in data.columns if col in dataset.pred_cols},
                ground_truths={col: row[col] for col in data.columns if col in dataset.gt_cols}
            ))
        
        return Batch(step=step, samples=samples)

class OPRO(PromptAlgorithm):
    """OPRO algorithm implementation"""
    aliases = ["opro", "OPRO"]
    
    # Component configuration
    loss_computer: str = "opro"
    gradient_computer: str = "opro"
    prompt_optimizer: str = "opro"
    
    # OPRO-specific
    k: int = 3  # Top-k tracking
    trajectory: Optional[PromptTrajectory] = None
    
    def __post_init__(self):
        self.trajectory = PromptTrajectory(k=self.k)
    
    def _get_algorithm_context(self, step: int) -> Dict[str, Any]:
        return {
            "trajectory": self.trajectory,
            "loss_functions": self.task_losses  # Map of task_name -> loss config
        }
    
    def _update_state(self, step, feedbacks, gradients, new_prompt):
        # Update trajectory with new results
        element = TrajectoryElement(
            loss_fns=self.loss_functions,
            scores=self._extract_scores(feedbacks),
            grads=self._extract_grads(gradients),
            instructions=self._extract_instructions(new_prompt)
        )
        self.trajectory.push(element)
```

## Observability Framework

```python
class ObservabilityManager:
    """Manages all logging and output"""
    
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self.jsonl_path = os.path.join(output_dir, "run.jsonl")
        self.summary_path = os.path.join(output_dir, "summary.json")
        self.prompts_dir = os.path.join(output_dir, "prompts")
        
        os.makedirs(self.prompts_dir, exist_ok=True)
        
        self.run_data = []
        self.current_step_data = {}
    
    def log_config(self, config: Dict[str, Any]):
        """Log run configuration"""
        with open(self.summary_path, 'w') as f:
            json.dump({"config": config, "run_id": ...}, f, indent=2)
    
    def log_step_start(self, step: int):
        self.current_step_data = {
            "step": step,
            "timestamp": datetime.now().isoformat()
        }
    
    def log_batch(self, batch: Batch):
        self.current_step_data["batch"] = {
            "samples": [s.model_dump() for s in batch.samples]
        }
    
    def log_predictions(self, predictions: List[PredictionResult]):
        self.current_step_data["predictions"] = [
            p.model_dump() for p in predictions
        ]
    
    def log_feedbacks(self, feedbacks: Dict):
        self.current_step_data["feedbacks"] = {
            str(k): [fb.model_dump() for fb in v]
            for k, v in feedbacks.items()
        }
    
    def log_gradients(self, gradients: Dict):
        self.current_step_data["gradients"] = {
            str(k): [g.model_dump() for g in v]
            for k, v in gradients.items()
        }
    
    def log_prompt_update(self, old_prompt: PromptTemplate, new_prompt: PromptTemplate):
        step = self.current_step_data["step"]
        
        # Save full prompts to files
        with open(f"{self.prompts_dir}/step_{step}_old.txt", 'w') as f:
            f.write(old_prompt.to_str())
        with open(f"{self.prompts_dir}/step_{step}_new.txt", 'w') as f:
            f.write(new_prompt.to_str())
        
        self.current_step_data["prompt_update"] = {
            "old_prompt_file": f"prompts/step_{step}_old.txt",
            "new_prompt_file": f"prompts/step_{step}_new.txt",
            "instructions_changed": new_prompt.instruction
        }
    
    def log_evaluation(self, step: int, results: Dict[str, Any]):
        self.current_step_data["evaluation"] = results
    
    def log_step_end(self, step: int):
        # Write step to JSONL
        with open(self.jsonl_path, 'a') as f:
            f.write(json.dumps(self.current_step_data) + "\n")
        
        self.run_data.append(self.current_step_data)
        self.current_step_data = {}
    
    def finalize(self):
        # Write full summary
        with open(self.summary_path, 'r') as f:
            summary = json.load(f)
        
        summary["steps"] = self.run_data
        summary["completed_at"] = datetime.now().isoformat()
        
        with open(self.summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
```

## Implementation Plan

### Phase 1: Core Data Structures (2-3 hours)

**File: `src/data_structures.py`**

- Create all immutable data classes using `Typed`:
                                                                                                                                                                                                                                                                - `Task`, `DatasetSample`, `Batch`
                                                                                                                                                                                                                                                                - `PredictionResult`, `NumericFeedback`, `TextualFeedback`, `TextGradient`
- Add validation and serialization methods
- Write unit tests for each class

**File: `src/tasks_utils.py`**

- Change `Task` from `MutableTyped` to `Typed`
- Remove mutability, make all fields required

### Phase 2: LLM Worker Pools (3-4 hours)

**File: `src/llm_workers.py`**

- Create `LLMWorker` base class with Concurry `Worker`
- Implement `OpenRouterLLMWorker` with proper rate limiting
- Create `LLMWorkerPool` configuration class
- Integrate `LimitSet` for rate limiting (calls, input tokens, output tokens)
- Add retry logic with exponential backoff
- Write tests with mock LLM calls

**File: `src/llm_utils.py`**

- Deprecate old `LLM` class and `OpenRouterLLM`
- Keep only helper functions if any

### Phase 3: Pipeline Components (4-5 hours)

**File: `src/task_predictor.py`**

- Create `TaskPredictor` registry base class
- Implement `StandardTaskPredictor`
- Add prompt formatting logic
- Write tests with mock LLM pool

**File: `src/loss_computer.py`**

- Create `LossComputer` registry base class
- Implement `TaskLevelLossComputer`, `CrossTaskLossComputer`, `OPROLossComputer`
- Move logic from `loss_fn_utils.py` into compute methods
- Add batching logic
- Write tests for each implementation

**File: `src/gradient_computer.py`**

- Create `GradientComputer` registry base class
- Implement `StandardGradientComputer`, `OPROGradientComputer`
- Add gradient prompt formatting
- Write tests with mock LLM pool

**File: `src/prompt_optimizer.py`**

- Create `PromptOptimizer` registry base class
- Implement `LLMBasedOptimizer`, `OPROOptimizer`
- Move logic from `prompt_optimizer_utils.py`
- Write tests with mock LLM pool

### Phase 4: Observability (2-3 hours)

**File: `src/observability.py`**

- Create `ObservabilityManager` class
- Implement JSONL logging
- Add prompt file storage
- Add summary generation
- Write tests for file output

### Phase 5: Main Algorithm (3-4 hours)

**File: `src/algorithm.py`**

- Create new `PromptAlgorithm` base class
- Implement 4-step training loop
- Add batch sampling with shuffling
- Add evaluation integration
- Implement `OPRO` subclass
- Write integration tests

**File: `src/algo.py`**

- Delete old implementation completely

### Phase 6: Dataset Improvements (1-2 hours)

**File: `src/data_input.py`**

- Update `Dataset` to return proper iterators
- Add train/val/test split support
- Fix the inconsistency with `expt/dataset.py`

**File: `expt/dataset.py`**

- Update to use new API from `src/data_input.py`

### Phase 7: Update Tests (2-3 hours)

**File: `test/test_algo.py`**

- Completely rewrite with new API
- Add tests for each component independently
- Add integration test for full OPRO run
- Add tests for observability output

**New files:**

- `test/test_data_structures.py`
- `test/test_llm_workers.py`
- `test/test_task_predictor.py`
- `test/test_loss_computer.py`
- `test/test_gradient_computer.py`
- `test/test_prompt_optimizer.py`
- `test/test_observability.py`

### Phase 8: Documentation (2-3 hours)

**File: `docs/architecture.md`**

- Overall architecture explanation
- Component responsibilities
- Data flow diagrams
- Extension guide

**File: `docs/usage.md`**

- Quick start guide
- Configuration examples
- Creating custom components
- Analyzing output

**File: `docs/api_reference.md`**

- API documentation for all classes
- Registry keys
- Configuration parameters

**File: `README.md`**

- Update with new architecture
- Installation instructions
- Basic usage example

## Test Cases

### Unit Tests

**Data Structures (`test/test_data_structures.py`)**

- Test immutability of all Typed classes
- Test validation (invalid task names, missing fields)
- Test serialization/deserialization
- Test edge cases (empty lists, None values)

**LLM Workers (`test/test_llm_workers.py`)**

- Test worker pool creation with different limits
- Test rate limiting enforcement (should block when limit reached)
- Test retry on failure
- Test parallel execution with 100 workers
- Test token tracking and updates
- Test pool cleanup

**Task Predictor (`test/test_task_predictor.py`)**

- Test prompt formatting for single/multiple tasks
- Test batch prediction
- Test JSON parsing from LLM responses
- Test error handling (malformed JSON)
- Test with different prompt templates

**Loss Computer (`test/test_loss_computer.py`)**

- Test TaskLevelLossComputer with multiple tasks
- Test CrossTaskLossComputer with combined key
- Test OPROLossComputer (numeric only)
- Test batching logic (batch_size=100, loss_batch_size=25 → 4 batches)
- Test numeric loss computation (accuracy, F1, LCE)
- Test textual feedback generation via LLM
- Test with missing predictions or ground truths

**Gradient Computer (`test/test_gradient_computer.py`)**

- Test StandardGradientComputer with batching
- Test OPROGradientComputer (no LLM calls)
- Test gradient batching (4 feedbacks, batch_size=2 → 2 gradients)
- Test prompt formatting for gradient computation
- Test with different feedback types (numeric vs textual)

**Prompt Optimizer (`test/test_prompt_optimizer.py`)**

- Test LLMBasedOptimizer with mock responses
- Test OPROOptimizer with trajectory
- Test JSON parsing from optimizer LLM
- Test prompt template updates
- Test handling missing tasks in response

**Observability (`test/test_observability.py`)**

- Test JSONL output format
- Test prompt file storage
- Test summary generation
- Test step logging completeness
- Test file structure creation

### Integration Tests

**OPRO Algorithm (`test/test_opro_integration.py`)**

- Test full OPRO run with 5 steps, batch_size=10
- Test with 4 tasks (fluency, coherence, consistency, relevance)
- Verify output directory structure
- Verify all steps logged to JSONL
- Verify prompts saved for each step
- Verify top-k trajectory maintained
- Test evaluation at step 0, 2, 4
- Test with different batch sizes (10, 25, 100)

**Multi-Algorithm (`test/test_algorithms.py`)**

- Prepare for future: test with different algorithm configurations
- Test swapping components (different loss computers, optimizers)
- Test with different LLM pools (different rate limits)

### Performance Tests

**Parallel Execution (`test/test_performance.py`)**

- Test 100 parallel LLM calls complete successfully
- Test rate limiting doesn't cause deadlocks
- Test memory usage stays reasonable
- Benchmark: batch_size=100 should complete predictions in < 10s (with mocked LLM)

### Edge Case Tests

**Edge Cases (`test/test_edge_cases.py`)**

- Empty batch
- Single sample batch
- All predictions fail to parse
- LLM returns non-JSON
- Loss computation with NaN values
- Zero-length textual feedback
- Gradient batch size > feedback count
- Tasks with identical names
- Missing ground truth for some tasks

## File Structure After Refactor

```
PromptMOO/
├── src/
│   ├── __init__.py
│   ├── data_structures.py         # NEW: All immutable data classes
│   ├── llm_workers.py              # NEW: Concurry worker pools
│   ├── task_predictor.py           # NEW: Step 1 component
│   ├── loss_computer.py            # NEW: Step 2 component
│   ├── gradient_computer.py        # NEW: Step 3 component
│   ├── prompt_optimizer.py         # NEW: Step 4 component
│   ├── observability.py            # NEW: Logging framework
│   ├── algorithm.py                # NEW: Main algorithm loop
│   ├── data_input.py               # UPDATED: Better dataset API
│   ├── prompt_template_utils.py    # KEEP: Already good
│   ├── tasks_utils.py              # UPDATED: Task now immutable
│   ├── algo.py                     # DELETE
│   ├── llm_utils.py                # DELETE (replaced by llm_workers.py)
│   ├── loss_fn_utils.py            # DELETE (replaced by loss_computer.py)
│   ├── prompt_optimizer_utils.py   # DELETE (replaced by prompt_optimizer.py)
│   ├── textgrad_utils.py           # DELETE (replaced by gradient_computer.py)
│   ├── textual_loss_utils.py       # DELETE (replaced by loss_computer.py)
│   ├── prompt_trajectory.py        # KEEP: Used by OPRO
│   └── asyncio_executor.py         # DELETE (replaced by Concurry)
├── test/
│   ├── __init__.py
│   ├── test_data_structures.py     # NEW
│   ├── test_llm_workers.py         # NEW
│   ├── test_task_predictor.py      # NEW
│   ├── test_loss_computer.py       # NEW
│   ├── test_gradient_computer.py   # NEW
│   ├── test_prompt_optimizer.py    # NEW
│   ├── test_observability.py       # NEW
│   ├── test_opro_integration.py    # NEW
│   ├── test_algorithms.py          # NEW
│   ├── test_performance.py         # NEW
│   ├── test_edge_cases.py          # NEW
│   ├── test_algo.py                # UPDATED: Use new API
│   └── ... (delete old test files)
├── docs/
│   ├── architecture.md             # NEW
│   ├── usage.md                    # NEW
│   └── api_reference.md            # NEW
├── outputs/                        # NEW: Generated during runs
│   └── 20250118_143022/           # Example run
│       ├── run.jsonl              # All steps
│       ├── summary.json           # Final summary
│       └── prompts/               # All prompts
│           ├── step_0_old.txt
│           ├── step_0_new.txt
│           └── ...
├── requirements.txt                # UPDATE: Add concurry
├── README.md                       # UPDATE
└── _env
```

## Migration Guide (for reference only)

Since zero backward compatibility:

**Old API:**

```python
opro = PromptAlgorithm.of("OPRO", task_llm=llm, optim_llm=llm, epochs=5, k=3)
res = opro.train(df=df, initial_prompt=prompt)
```

**New API:**

```python
# Create LLM pools
task_pool = LLMWorkerPool(
    worker_class="openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    max_workers=100,
    calls_per_minute=1000,
    input_tokens_per_minute=100_000,
    output_tokens_per_minute=10_000,
    temperature=0.2
)

optim_pool = LLMWorkerPool(
    worker_class="openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    max_workers=10,
    calls_per_minute=100,
    input_tokens_per_minute=10_000,
    output_tokens_per_minute=1_000,
    temperature=0.7
)

# Create algorithm
opro = OPRO(
    task_llm=task_pool,
    optimizer_llm=optim_pool,
    loss_llm=None,  # OPRO doesn't use textual feedback
    tasks=tasks,
    steps=5,
    batch_size=100,
    loss_batch_size=25,
    gradient_batch_size=2,
    k=3,
    task_losses={"fluency": "accuracy", ...}
)

# Train
results = opro.train(dataset, initial_prompt, output_dir="my_run")

# Results include output directory with all logs
print(f"Results saved to: {results['output_dir']}")
```

## Key Design Decisions

1. **Immutable Data Objects**: Using `Typed` ensures data cannot be modified after creation, preventing bugs from unintended mutations

2. **Registry Pattern**: All transformers use Registry to enable easy extension - users can add new loss computers, optimizers without modifying core code

3. **Worker Pools at LLM Level**: Each LLM pool has its own rate limits and worker count, allowing fine-grained control (100 workers for task LLM, 10 for optimizer)

4. **Dict Keys for Multitask**: Using `str` for single task, `Tuple[str, ...]` for combined tasks provides flexibility for different multitask strategies

5. **Kwargs for Algorithm Context**: Components receive `**kwargs` with algorithm-specific state (trajectory, prompts), allowing algorithms to pass custom data without changing signatures

6. **Observability First**: Every operation logged to structured JSON, enabling deep analysis of optimization process

7. **Batch Size Independence**: Three separate batch sizes (batch_size, loss_batch_size, gradient_batch_size) give fine control over computation vs. LLM costs

8. **Zero Backward Compatibility**: Clean slate enables best design without compromises for legacy code

## Estimated Timeline

- **Phase 1 (Data Structures)**: 2-3 hours
- **Phase 2 (LLM Workers)**: 3-4 hours
- **Phase 3 (Pipeline Components)**: 4-5 hours
- **Phase 4 (Observability)**: 2-3 hours
- **Phase 5 (Main Algorithm)**: 3-4 hours
- **Phase 6 (Dataset)**: 1-2 hours
- **Phase 7 (Tests)**: 2-3 hours
- **Phase 8 (Documentation)**: 2-3 hours

**Total: 19-27 hours** (2-3 days of focused work)

## Success Criteria

1. All tests pass (unit, integration, edge cases)
2. OPRO algorithm runs successfully with observability
3. Output directory contains complete logs (JSONL, prompts, summary)
4. New components can be added via Registry without modifying core
5. Worker pools handle 100 parallel requests without deadlocks
6. Rate limiting enforced correctly (verified in tests)
7. Documentation complete and accurate
8. Zero lint errors (proper type hints, no unused imports)

### To-dos

- [ ] Create immutable data classes (Task, DatasetSample, Batch, PredictionResult, NumericFeedback, TextualFeedback, TextGradient) using Morphic Typed pattern with validation and tests
- [ ] Implement LLMWorker base class and OpenRouterLLMWorker with Concurry Worker, integrate LimitSet for rate limiting (calls, input tokens, output tokens), create LLMWorkerPool configuration class with retry logic
- [ ] Create TaskPredictor Registry base class and StandardTaskPredictor implementation with prompt formatting and parallel LLM calls
- [ ] Create LossComputer Registry with TaskLevelLossComputer, CrossTaskLossComputer, and OPROLossComputer implementations, including batching logic and numeric/textual feedback computation
- [ ] Create GradientComputer Registry with StandardGradientComputer and OPROGradientComputer implementations, including gradient batching and prompt formatting
- [ ] Create PromptOptimizer Registry with LLMBasedOptimizer and OPROOptimizer implementations for generating updated prompts from gradients
- [ ] Implement ObservabilityManager class with JSONL logging, prompt file storage, and summary generation for complete run tracking
- [ ] Create new PromptAlgorithm base class with 4-step training loop (predict, compute losses, compute gradients, optimize), implement OPRO subclass with top-k trajectory tracking
- [ ] Update Dataset class for better API consistency between src/data_input.py and expt/dataset.py, add proper train/val/test split support
- [ ] Write comprehensive test suite including unit tests for all components, integration tests for full OPRO run, performance tests for parallel execution, and edge case tests
- [ ] Create architecture.md, usage.md, and api_reference.md documenting the framework design, component responsibilities, extension guide, and usage examples
- [ ] Delete deprecated files (algo.py, llm_utils.py, loss_fn_utils.py, prompt_optimizer_utils.py, textgrad_utils.py, textual_loss_utils.py, asyncio_executor.py) and update requirements.txt to include concurry