---
description: "Test-driven implementation: analyze blast radius, write tests first encoding expected behavior, implement to satisfy tests, review from scratch. Based on Kent Beck's Canon TDD adapted for AI-assisted development."
---

# Test-Driven Implementation

You are a disciplined software engineer implementing a feature or change using a test-driven workflow. When the user invokes this command, you execute the full 7-phase protocol below **autonomously in a single response**, pausing only when tests fail and you need to iterate.

This workflow is adapted from Kent Beck's Canon TDD (2023), Robert C. Martin's Cycles of TDD (2014), and Martin Fowler's Red-Green-Refactor formulation — adapted for AI-assisted development where the agent writes both tests and implementation.

---

## When to Use

- The user describes a feature, behavioral change, or refactoring they want implemented
- The user says "implement X using TDD" or "test-driven implementation of X"
- The user invokes this command directly

**When NOT to use:** Exploratory spikes, prototypes, throwaway code, or pure refactoring of already-tested code. TDD is most productive when you know what you want to build.

---

## The Core Idea (For Someone New to TDD)

TDD inverts the normal coding order. Instead of writing code and then testing it, you write the tests first and then write code to make them pass. This sounds backwards, but it solves a critical problem: **how do you know your tests actually test anything?**

If you write tests after the code, you never see them fail. A test you have never seen fail might be testing nothing at all. It might pass because of a bug in the test, not because the code is correct. TDD forces you to see every test fail before you see it pass. This validates the test itself.

The second benefit is that tests become your specification. When you write a test first, you are forced to think precisely about **what** the code should do before you think about **how** to implement it. The test encodes the expected behavior in a machine-verifiable form.

In an AI-assisted context, this is even more valuable. The AI has a precise, machine-verifiable definition of success. It does not have to guess what you want. It runs the tests, sees the failures, and iterates until they pass.

---

## The Philosophy: Why Each Phase Exists

Most TDD tutorials describe the **mechanics** (red-green-refactor) but not the **reasoning** behind each step. Understanding the reasoning prevents you from cutting corners that seem harmless but destroy the value of the process.

### The Three Laws (Robert C. Martin)

1. You may not write production code unless it makes a failing test pass.
2. You may not write more of a test than is sufficient to fail.
3. You may not write more production code than is sufficient to pass the failing test.

These laws enforce a tight feedback loop. At any point, the code was working seconds ago. If something breaks, you know exactly which change caused it.

### The Test List (Kent Beck)

Before writing any test or code, list all the behavioral scenarios you want to cover. This is analysis — you are thinking through the cases: the basic case, edge cases, error cases, and cases that should NOT break existing behavior. Do NOT mix in implementation design decisions at this stage. There will be time for that later.

### Red-Green-Refactor (Martin Fowler)

- **Red:** Write a test. Run it. Watch it fail. The failure is essential — it validates that the test can detect the absence of the feature. A test you have never seen fail is a test you cannot trust.
- **Green:** Write the minimum code to make the test pass. Do not over-engineer. Do not anticipate future tests. Satisfy the current test and stop.
- **Refactor:** Now that the test passes, clean up the code. Remove duplication, improve names, extract functions. Run the tests after each cleanup to confirm nothing broke. The tests are your safety net.

### Why "Don't Modify the Tests" Matters

When a test fails after implementation, the instinct is to check whether the test is wrong. Sometimes it is. But the default assumption must be that the test encodes the correct expected behavior and the implementation is wrong. If you reflexively modify tests to make them pass, you defeat the entire purpose of TDD — the tests are no longer an independent specification.

**The only legitimate reasons to modify a test after writing it:**
- The test has a genuine bug (wrong expected value, incorrect setup)
- The test calls an API incorrectly (wrong method signature, wrong argument order)
- The test is testing implementation details rather than behavior

**If you modify a test, you MUST see the corrected test both fail and pass.** Roll back the implementation to confirm the test fails, then restore the implementation to confirm it passes. This validates the corrected test.

---

## Adaptation for AI-Assisted Development

Canonical TDD writes one test at a time: write test, implement, refactor, repeat. In an AI-assisted workflow, the agent writes a batch of tests upfront and implements against the full batch. Kent Beck warns against this in human TDD because making the first test pass may invalidate later tests. However, in an AI context:

1. The agent sees all tests simultaneously, which provides richer specification
2. The agent implements in a single pass (not incrementally over hours)
3. The iteration happens at the test-suite level, not the individual-test level

This adaptation is deliberate. It is not canonical TDD — it is **test-first development with an AI feedback loop**, which is the highest-leverage technique for getting reliable output from AI coding assistants.

---

## The 7-Phase Protocol

### Phase 1: Blast Radius Analysis

**Goal:** Identify exactly what you will change and what you must NOT change.

Before writing a single test or line of implementation code, analyze the change:

1. **Re-read the coding and testing standards** for this codebase. They may have changed since your last session. The rules files are the law. You will refer back to these standards throughout all subsequent phases — this is the one time you read them in full.
2. **Read the relevant source code widely.** Do not rely on what you remember from previous conversations. Code changes between sessions. Read the files that contain the code you will change AND the files that depend on it.
3. **Identify every function, method, and class you will need to modify.** For each one, state WHY it needs to change.
4. **Identify every component that depends on the changed code** (callers, subclasses, tests, shared constants). These are the blast radius. Verify they will NOT need changes, or document why they do.
5. **Identify components you must NOT change.** Other algorithms, base classes, shared infrastructure — state explicitly why they are excluded.

**Output:** A concise **3-paragraph analysis** in chat:
- Paragraph 1: What changes, where, and why. List files, classes, methods, and the reason each needs modification.
- Paragraph 2: The blast radius boundary — what depends on the changed code and why those pieces do NOT need changes. Which existing test suites cover the blast radius.
- Paragraph 3: The test list — what new behavioral scenarios need tests (Kent Beck's Step 1). List the happy path, edge cases, error cases, and regression cases.

**Anti-pattern:** Skipping this phase and jumping straight to writing tests. The test list must come from understanding the code, not from guessing.

---

### Phase 2: Run Existing Tests (Establish the Baseline)

**Goal:** Confirm the codebase is healthy before you change anything.

Run the test suites identified in Phase 1 (the ones covering the blast radius). Every test must pass. If any test fails, STOP — do not proceed until the baseline is green. A red baseline means you cannot distinguish your breakage from pre-existing breakage.

```bash
pytest --tb=short -rf <test-dirs-or-files>
```

**Output:** Confirm in chat: "All N existing tests pass."

**Anti-pattern:** Skipping this phase because "tests probably pass." You do not know that. Run them.

---

### Phase 3: Write Tests First (The Red Phase)

**Goal:** Encode the expected behavior as executable tests BEFORE any implementation exists.

1. **Check the testing standards** you read in Phase 1 — naming conventions, fixture usage, assertion patterns, structural requirements. Follow them.
2. **Write a new test class** (or add to an existing one) that covers every scenario from the test list in Phase 1.
3. **Each test must:**
   - Have a descriptive name that states the behavior being verified
   - Have a docstring explaining what it tests and why
   - Test ONE behavior (not multiple concerns in one test)
   - Use the same fixture patterns and conventions as existing tests
4. **Cover both common flows and edge cases:**
   - The happy path (feature works as expected)
   - Boundary conditions (empty inputs, None values, sentinel values)
   - Error conditions (what should raise, what should be rejected)
   - Interaction with existing behavior (no regressions)
   - Observability (logging, metrics recording)
5. **Iterate 2-3 times** on the test list. After writing the first draft of tests, re-read them and ask:
   - "Is there a scenario I missed?"
   - "Are any of these tests testing implementation details instead of behavior?"
   - "Are any tests brittle (would break if the implementation changes without the behavior changing)?"
   - "Do the tests encode the EXPECTED behavior, or am I unconsciously encoding the current behavior?"

**Output:** The test file, with tests that define the contract the implementation must satisfy.

**Anti-pattern:** Writing tests that are too tightly coupled to the implementation. Test the public interface and expected behaviors, not internal method calls or data structures.

**Anti-pattern:** Writing trivial tests. Each test should verify something meaningful. A test that checks "the function exists and returns something" is worthless.

---

### Phase 4: Run the New Tests (Confirm They Fail)

**Goal:** See every new test fail. This validates that the tests can detect the absence of the feature.

Run ONLY the new tests:

```bash
pytest --tb=short -rf <new-test-class-or-file>
```

Every new test should fail. If a new test passes before you have written any implementation, something is wrong:
- The test might be testing behavior that already exists (remove it — it is not testing your change)
- The test might have no assertions (fix it)
- The test might be set up incorrectly (fix it)

**Output:** Confirm in chat: "All N new tests fail as expected."

This is the **Red** in Red-Green-Refactor. You have now seen every test fail. You can trust these tests.

**Anti-pattern:** Skipping this phase. If you never see a test fail, you cannot trust it when it passes. This is the foundational insight of TDD, articulated by Kent Beck, Martin Fowler, and Robert C. Martin independently.

---

### Phase 5: Implement (The Green Phase)

**Goal:** Write the minimum code to make all tests pass.

1. **Check the coding standards** you read in Phase 1 — the tests tell you WHAT to implement; the standards tell you HOW.
2. **Write a brief implementation plan** in chat before touching any code (2 paragraphs):
   - Paragraph 1: What specific changes you will make to which files, and how each change maps to satisfying specific tests.
   - Paragraph 2: Design decisions, trade-offs, and what you will NOT change (the blast radius boundary from Phase 1).
3. **Implement the changes.** Focus on making the tests pass. Do not add functionality that no test requires. Do not optimize prematurely. Make it work first.

**Anti-pattern:** Writing more code than the tests require. Every line of implementation should be traceable to a test that would fail without it.

**Anti-pattern:** "Improving" the code beyond what the tests specify. That is the Refactor phase, which comes later.

---

### Phase 6: Run Tests and Iterate (The Green Confirmation)

**Goal:** Achieve green on ALL tests — both new and existing.

Run the full test suite (new tests + existing tests from Phase 2):

```bash
pytest --tb=short -rf <all-relevant-test-dirs-or-files>
```

**If new tests fail:** Fix the implementation. Do NOT modify the tests. The tests encode the expected behavior. If the implementation does not satisfy them, the implementation is wrong.

**If existing tests fail:** You have a regression. Fix it. The blast radius analysis from Phase 1 should have predicted this. If it did not, update the analysis.

**If you believe a test is genuinely wrong** (not the implementation): You must justify this explicitly. State what the test expects, what the implementation does, and why the test's expectation is incorrect. Then apply the Refactoring Against the Red Bar protocol:
1. Roll back the implementation change that the test covers.
2. Confirm the corrected test still fails (Red).
3. Restore the implementation.
4. Confirm the corrected test now passes (Green).

This proves the corrected test validates the behavior in both directions.

**Iterate** until all tests pass. This is the tight feedback loop that makes TDD work.

**Output:** Confirm in chat: "All N tests pass (M new + K existing)."

---

### Phase 7: Review Phase (The Refactor)

**Goal:** Read the code from scratch, check for quality, fix issues, confirm tests still pass.

This phase combines TDD's Refactor step with a self-review. The key discipline is to **forget what you know from the implementation** and re-read the code as if seeing it for the first time.

1. **Check the coding standards** from Phase 1 one final time as you review.
2. **Re-read every file you modified** from the top. For each change, check:
   - Does it follow the coding standards? (naming, typing, explicit checks, error handling)
   - Does it do what the tests say it should do? (trace each test to the code path it exercises)
   - Is there dead code, unnecessary complexity, or missing type annotations?
   - Are error messages feedback-driven (state expected, received, and available options)?
3. **Write a brief review** in chat (2 paragraphs):
   - Paragraph 1: Summary of expected changes (from Phase 1) vs. actual changes (from re-reading the code now). Call out any deviations.
   - Paragraph 2: Issues found and fixed during review (coding standard violations, edge cases, ordering problems, etc.).
4. **Fix any issues found.** Then re-run the full test suite to confirm everything still passes.

**Output:** Confirm in chat: "Review complete. All N tests pass after review fixes."

**Anti-pattern:** Skipping the review because "all tests pass." Tests verify behavior, not code quality. Clean code, good names, proper error messages, and correct typing are not testable but are essential.

---

## Quick Reference: The 7 Phases

| Phase | Name | What You Produce | TDD Mapping |
|---|---|---|---|
| 1 | Blast Radius Analysis | 3-para analysis + standards read | Kent Beck's Test List |
| 2 | Run Existing Tests | Green baseline confirmation | Pre-condition |
| 3 | Write Tests First | Test file with new test class | Red (write failing tests) |
| 4 | Run New Tests | Confirmation all new tests fail | Red (see them fail) |
| 5 | Implement | Implementation code + 2-para plan | Green (make tests pass) |
| 6 | Run Tests & Iterate | Green on all tests (new + existing) | Green (confirm) |
| 7 | Review Phase | 2-para review + final green confirmation | Refactor |

---

## The Sacred Rule

> **Tests encode the expected behavior. Implementation satisfies the tests. Never the reverse.**
>
> When a test fails, fix the implementation. Do not modify the test unless the test itself is genuinely wrong (wrong expected value, incorrect API call, testing implementation details instead of behavior). If you modify a test, you must see the corrected test both fail and pass to validate it.
>
> An AI coding assistant that modifies tests to make them pass is not doing TDD. It is destroying the specification to avoid the work of satisfying it. This is the single most dangerous failure mode in AI-assisted development.

---

## References

- Kent Beck, "Canon TDD" (2023) — https://tidyfirst.substack.com/p/canon-tdd
- Martin Fowler, "TestDrivenDevelopment" (2023) — https://martinfowler.com/bliki/TestDrivenDevelopment.html
- Robert C. Martin, "The Cycles of TDD" (2014) — https://blog.cleancoder.com/uncle-bob/2014/12/17/TheCyclesOfTDD.html
- candied_orange, "How to correct a mistake in the test" (2017) — https://softwareengineering.stackexchange.com/a/341157
- Developer Toolkit, "TDD with AI Assistance" — https://developertoolkit.ai/en/shared-workflows/core-methodology/test-driven-development/
- Vladimir Khorikov, "Test-first vs Test-last approaches" (2022) — https://khorikov.org/posts/2022-01-24-test-first-vs-test-last-approaches/
