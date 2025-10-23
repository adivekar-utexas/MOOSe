# Kwargs-Only Function Updates - Summary

## Overview
Updated all functions with 3+ parameters to use kwargs-only pattern (with `*` after `self`) to prevent parameter ordering issues when adding new parameters.

## Pattern Applied

**Before**:
```python
def function(self, param1: Type1, param2: Type2, param3: Type3):
    ...
```

**After**:
```python
def function(self, *, param1: Type1, param2: Type2, param3: Type3):
    ...
```

**Call Sites Updated**:
```python
# Before
result = obj.function(val1, val2, val3)

# After
result = obj.function(param1=val1, param2=val2, param3=val3)
```

## Files Updated

### 1. loss_computer.py

#### Functions Updated (Signatures)
1. `TaskLevelLossComputer._batch_predictions(*, predictions, ground_truths, task, batch_size)`
2. `TaskLevelLossComputer._compute_numeric_loss(*, predictions, ground_truths, task, loss_fn_config)`
3. `TaskLevelLossComputer._compute_textual_feedback(*, predictions, ground_truths, task, loss_fn_config, llm_pool)`
4. `TaskLevelLossComputer._build_feedback_prompt(*, predictions, ground_truths, task, loss_fn_config)`

#### Call Sites Updated

**In TaskLevelLossComputer.compute()**:
```python
# _batch_predictions calls
task_batches = self._batch_predictions(
    predictions=predictions,
    ground_truths=ground_truths,
    task=task,
    batch_size=loss_batch_size,
)

# _compute_numeric_loss calls
numeric = self._compute_numeric_loss(
    predictions=pred_batch,
    ground_truths=gt_batch,
    task=task,
    loss_fn_config=loss_fn_config,
)

# _compute_textual_feedback calls (in TaskWorker.submit)
future = self._task_worker.submit(
    self._compute_textual_feedback,
    predictions=pred_batch,
    ground_truths=gt_batch,
    task=task,
    loss_fn_config=loss_fn_config,
    llm_pool=llm_pool,
)
```

**In _compute_textual_feedback()**:
```python
# _build_feedback_prompt calls
feedback_prompt = self._build_feedback_prompt(
    predictions=predictions,
    ground_truths=ground_truths,
    task=task,
    loss_fn_config=loss_fn_config,
)
```

**In OPROLossComputer.compute()**:
```python
# Calls to task_computer methods
task_batches = task_computer._batch_predictions(
    predictions=predictions,
    ground_truths=ground_truths,
    task=task,
    batch_size=loss_batch_size,
)

numeric = task_computer._compute_numeric_loss(
    predictions=pred_batch,
    ground_truths=gt_batch,
    task=task,
    loss_fn_config=loss_fn_config,
)
```

**In GPOLossComputer.compute()** and **TextGradLossComputer.compute()**:
- Same pattern as OPRO for calling `task_computer._batch_predictions()`
- Same pattern for `task_computer._compute_numeric_loss()`  
- TaskWorker.submit calls for `task_computer._compute_textual_feedback()`

### 2. gradient_computer.py

#### Functions Updated (Signatures)
1. `StandardGradientComputer._process_gradient_batch(*, fb_batch, task_key, prompt_template, tasks, llm_pool)`
2. `StandardGradientComputer._batch_feedbacks(*, feedbacks, batch_size)`
3. `StandardGradientComputer._build_gradient_prompt(*, feedbacks, task_key, prompt_template, tasks)`
4. `GPOGradientComputer._batch_feedbacks(*, feedbacks, batch_size)`
5. `GPOGradientComputer._process_task_gradient(*, fb_list, task_key, prompt_template, tasks, llm_pool)`
6. `GPOGradientComputer._build_gradient_prompt(*, feedbacks, task_key, prompt_template, tasks)`
7. `TextGradGradientComputer._batch_feedbacks(*, feedbacks, batch_size)`
8. `TextGradGradientComputer._process_task_gradient(*, fb_list, task_key, prompt_template, tasks, llm_pool)`
9. `TextGradGradientComputer._build_gradient_prompt(*, feedbacks, task_key, prompt_template, tasks)`

#### Call Sites Updated

**In StandardGradientComputer.compute()**:
```python
# _batch_feedbacks calls
feedback_batches = self._batch_feedbacks(
    feedbacks=feedback_list, batch_size=gradient_batch_size
)

# TaskWorker.submit calls
future = self._task_worker.submit(
    self._process_gradient_batch,
    fb_batch=fb_batch,
    task_key=task_key,
    prompt_template=prompt_template,
    tasks=tasks,
    llm_pool=llm_pool,
)
```

**In StandardGradientComputer._process_gradient_batch()**:
```python
# _build_gradient_prompt calls
grad_prompt = self._build_gradient_prompt(
    feedbacks=fb_batch,
    task_key=task_key,
    prompt_template=prompt_template,
    tasks=tasks,
)
```

**In GPOGradientComputer.compute()** and **TextGradGradientComputer.compute()**:
```python
# _batch_feedbacks calls
feedback_batches = self._batch_feedbacks(
    feedbacks=feedback_list, batch_size=gradient_batch_size
)

# TaskWorker.submit calls
future = self._task_worker.submit(
    self._process_task_gradient,
    fb_list=fb_batch,
    task_key=task_key,
    prompt_template=prompt_template,
    tasks=tasks,
    llm_pool=llm_pool,
)
```

**In GPOGradientComputer._process_task_gradient()** and **TextGradGradientComputer._process_task_gradient()**:
```python
# _build_gradient_prompt calls
grad_prompt = self._build_gradient_prompt(
    feedbacks=fb_list,
    task_key=task_key,
    prompt_template=prompt_template,
    tasks=tasks,
)
```

### 3. algorithm.py

#### Functions Updated (Signatures)
1. `PromptAlgorithm._sample_batch(*, data, dataset, step, full=False)`

#### Call Sites Updated

**In PromptAlgorithm.train()**:
```python
batch = self._sample_batch(data=train_data, dataset=dataset, step=step)
```

**In PromptAlgorithm.evaluate()**:
```python
test_batch = self._sample_batch(
    data=test_data, dataset=dataset, step=step, full=True
)
```

## Benefits

### 1. Prevention of Parameter Order Bugs
- Adding a new parameter won't break existing code
- Clear and explicit which argument is which
- IDE autocomplete works better with named parameters

### 2. Self-Documenting Code
- Function calls are more readable
- No need to check function signature to understand what each argument means
- Easier code review

### 3. Refactoring Safety
- Can reorder parameters in function signature without breaking calls
- Can add optional parameters anywhere (not just at the end)
- Better support for future changes

## Example Scenario

**Before (Positional Args)**:
```python
# Function definition
def _compute_numeric_loss(self, predictions, ground_truths, task, loss_fn_config):
    ...

# Call site - what do these values mean?
result = self._compute_numeric_loss(pred_batch, gt_batch, task, config)

# Adding a new parameter requires updating ALL calls
def _compute_numeric_loss(self, predictions, ground_truths, task, loss_fn_config, new_param):
    ...

# All existing calls are now broken!
result = self._compute_numeric_loss(pred_batch, gt_batch, task, config)  # ❌ Missing new_param
```

**After (Kwargs-Only)**:
```python
# Function definition
def _compute_numeric_loss(self, *, predictions, ground_truths, task, loss_fn_config):
    ...

# Call site - explicit and clear
result = self._compute_numeric_loss(
    predictions=pred_batch,
    ground_truths=gt_batch,
    task=task,
    loss_fn_config=config,
)

# Adding a new parameter with default value doesn't break existing calls
def _compute_numeric_loss(
    self, *, predictions, ground_truths, task, loss_fn_config, new_param=None
):
    ...

# Existing calls still work! ✅
result = self._compute_numeric_loss(
    predictions=pred_batch,
    ground_truths=gt_batch,
    task=task,
    loss_fn_config=config,
)
```

## Testing Recommendations

1. Run all existing tests to ensure behavior unchanged
2. Try calling functions with positional args (should fail)
3. Verify IDE autocomplete works correctly
4. Check that error messages are clear when missing required kwargs

## Statistics

- **Functions updated**: 14 total
  - loss_computer.py: 4 functions
  - gradient_computer.py: 9 functions (3 classes × 3 functions each)
  - algorithm.py: 1 function

- **Call sites updated**: ~30 total
  - Direct calls: ~15
  - TaskWorker.submit calls: ~15

- **Lines changed**: ~200 total across 3 files

## Backward Compatibility

**Breaking Change**: ❌ All calls to updated functions must use kwargs

**Migration Required**: Yes - any external code calling these functions must be updated

**Internal Impact**: ✅ All internal call sites already updated

## Future Improvements

With kwargs-only pattern in place, we can now:
1. Add new optional parameters without breaking changes
2. Reorder parameters for better readability
3. Deprecate parameters more easily
4. Provide better error messages for missing parameters

