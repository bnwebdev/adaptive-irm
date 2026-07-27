# Repository Working Agreement

These instructions apply to the entire repository.

## Plans, Tasks, and Status

- Treat `plans/`, `tasks/`, `docs/`, and `status.md` as part of the implementation, not as optional notes.
- When the user asks to **implement a plan**, do not immediately change production code. First:
  1. Create or update `plans/{plan_name}.md`.
  2. Create `tasks/{plan_name}/task_0.md`, `task_1.md`, and subsequent task files.
  3. Add the plan and every task to `status.md`.
  4. Leave every unstarted task as `[TODO]`.
  5. Ask for approval to begin the first task.
- If a plan already has plan and task files, use those files instead of creating a duplicate plan.
- Work on only one approved task at a time.
- Before starting a task, mark its plan `[IN PROGRESS]`, mark the task `[IN PROGRESS]`, and set `ACTUAL IN PROGRESS TASK` in `status.md`.
- After finishing a task:
  1. Run the validation described in that task.
  2. Update all affected documentation in `docs/`.
  3. Mark the task `[DONE]` in `status.md`.
  4. Update the plan status to `[DONE]` only when all its tasks are complete.
  5. Set `ACTUAL IN PROGRESS TASK` to `None — awaiting approval`.
  6. Report the result and suggest the next task or plan.
  7. Wait for explicit user approval before starting the next task.
- Do not combine multiple tasks into one implementation turn unless the user explicitly approves that scope.
- Do not mark a task complete when required documentation or validation is unfinished.

Use this exact status structure:

```markdown
# Status

## Plans

1. Plan Name [TODO]
   - Task 1 name [TODO]
   - Task 2 name [TODO]
2. Plan Name [DONE]
   - Task 1 name [DONE]
   - Task 2 name [DONE]
3. Plan Name [IN PROGRESS]
   - Task 1 name [DONE]
   - Task 2 name [IN PROGRESS]
   - Task 3 name [TODO]

## Actual In-Progress Task

ACTUAL IN PROGRESS TASK: Task 2 name
```

## Task File Requirements

Every task file must be self-contained enough for a junior or middle-level developer to implement. It must include:

- a title;
- context explaining how the task contributes;
- prerequisites and explicit scope boundaries;
- a detailed implementation description;
- pseudocode for new interfaces and non-obvious control flow;
- expected error behavior;
- validation steps and acceptance criteria.

Prefer small tasks and reviewable commits. Each task should implement one concern and remain independently reversible.

## Documentation

- Read the relevant files in `docs/` before planning or implementing a change.
- Treat documentation as the description of the current implemented system, not the desired future system.
- Update affected documentation during every task.
- Keep architecture, configuration, training, inference, data processing, and checkpoint documentation synchronized with the code.
- If implementation and documentation disagree, resolve the disagreement before completing the task.

## Code Style

- Put reusable constants in dedicated constant files.
- Put reusable utility functions in dedicated utility files.
- Define no more than one class or one utility function per file.
- Do not define a class and an unrelated utility function in the same file.
- Reuse existing constants and utilities before adding new ones.
- Do not duplicate model names, configuration keys, path fragments, status labels, or error messages across files when they can be shared safely.
- Avoid shorthand and abbreviated names. Use complete, human-readable names such as `configuration`, `injection`, `parameter`, and `directory`.
- Avoid names such as `cfg`, `ctx`, `mgr`, `util`, `tmp`, or single-letter variables outside narrow mathematical expressions.
- Prefer explicit imports. Do not introduce wildcard imports.
- Keep functions focused and make control flow readable without relying on comments to explain compressed expressions.
- Preserve existing user changes and avoid unrelated formatting or file movement.

## Validation and Commits

- A task corresponds to one focused commit unless the user asks for a different commit structure.
- After every task or edit, leave all new changes unstaged so the user can compare committed and already-staged content against the unstaged work.
- Do not stage files or modify the existing Git index unless the user explicitly asks for staging.
- Do not create a commit unless the user explicitly asks for a commit.
- Add focused validation with the task that introduces the behavior.
- Do not mix logical changes with broad renames, formatting passes, or unrelated cleanup.
- Before completing a task, inspect the diff and confirm that only approved task scope is present.
- Never place credentials in source, configuration, documentation examples, task files, or Git history.
