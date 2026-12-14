# WORKFLOW GATES

Two mandatory rules for every future milestone. See also [PLAN](archive/PLAN.md), [DEVIATIONS](DEVIATIONS.md).

## 1. Bug-Fix Gate (`how` -> `why`)

Before editing production code for a bug fix:

1. **how**: add a reproduction test that fails on the current code. Run it and confirm it fails for the
   reported reason, not for a typo or fixture error.
2. **why**: state the traced root cause in the commit body or `docs/DEVIATIONS.md`: the line or
   assumption that is wrong, and why it produced the symptom. A guess is not a root cause.
3. Only then change production code. The reproduction test must pass, with the rest of
   `.venv/bin/pytest -m "not slow and not gpu" -q` green.

A fix with no failing-first test, or no stated cause, is not accepted.

## 2. Milestone Deslop Pass

Every milestone ends with a subtraction-only cleanup task. It may only delete or inline:

- dead wrappers and one-call helpers,
- unused compatibility paths, flags and config fields,
- comments that restate the code.

It adds no features and changes no behaviour: tests and `.venv/bin/ruff check .` stay green, and the
diff has more deletions than additions.
