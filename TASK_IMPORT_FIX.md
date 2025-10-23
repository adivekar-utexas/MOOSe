# Task Import Issue and Fix

## Problem

When instantiating the `OPRO` class in a Jupyter notebook, you encountered this error:

```
ValidationError: 1 validation error for OPRO
tasks.0
  Value error, data must be a dictionary, got <class 'prompt_moo.tasks_utils.Task'>
```

## Root Cause

The codebase had **two different `Task` classes**:

1. **`prompt_moo.tasks_utils.Task`** - The old definition
2. **`prompt_moo.data_structures.Task`** - The new canonical definition

The `OPRO` class (in `algorithm.py`) imports and expects `Task` from `data_structures`, but the notebook was importing `Task` from `tasks_utils`. Even though both classes had identical fields, **Pydantic treats them as different types** because they are different class objects in memory.

## The Fix

Updated `src/prompt_moo/tasks_utils.py` to **re-export** the `Task` class from `data_structures`:

```python
"""Task data structure - re-exported from data_structures for backward compatibility."""

# Re-export Task from data_structures to maintain backward compatibility
from .data_structures import Task

__all__ = ["Task"]
```

Now, both import paths reference the same class:
- `from prompt_moo.tasks_utils import Task`  → `prompt_moo.data_structures.Task`
- `from prompt_moo.data_structures import Task` → `prompt_moo.data_structures.Task`

## How to Apply the Fix in Your Notebook

Since Jupyter kernels cache module imports, you need to **restart the kernel** to apply this fix:

1. In Jupyter, click `Kernel` → `Restart Kernel` (or press `00` in command mode)
2. Re-run all cells from the beginning
3. The OPRO instantiation should now work

## Verification

The fix has been verified with the test script `test_opro_instantiation.py`, which successfully:
1. Creates a `Task` instance
2. Creates `LLMWorkerPool` instances
3. Instantiates an `OPRO` object
4. Confirms all components are correctly configured

Run the test script to verify:
```bash
python test_opro_instantiation.py
```

Expected output:
```
================================================================================
Testing OPRO Instantiation
================================================================================

1. Creating Task...
✓ Task created: fluency
  Task type: <class 'prompt_moo.data_structures.Task'>
  Task module: prompt_moo.data_structures

2. Creating LLM Worker Pools...
✓ Task LLM pool created: task_llm
✓ Optimizer LLM pool created: optimizer_llm

3. Creating Initial Prompt...
✓ Initial prompt created

4. Instantiating OPRO...
✓ OPRO instance created successfully!
  Algorithm: OPRO
  Steps: 5
  Batch size: 10
  Top-k: 3
  Tasks: ['fluency']

================================================================================
✓ ALL TESTS PASSED!
================================================================================
```

## Why This Happened

During the refactoring, we created a new canonical `Task` definition in `data_structures.py` but kept the old one in `tasks_utils.py` for backward compatibility. However, having two separate class definitions (even with identical structure) causes type checking to fail because Python class identity is based on the class object itself, not its structure.

The proper solution is to have **one source of truth** (`data_structures.Task`) and re-export it from other modules for backward compatibility.

## Future Considerations

To avoid similar issues:
1. Always define data classes in `data_structures.py`
2. Use re-exports (not duplicate definitions) for backward compatibility
3. When refactoring, update all imports to use the canonical location
4. In notebooks, restart the kernel after module structure changes

