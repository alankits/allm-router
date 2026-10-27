---
description: Start or continue a phase of the LLM router plan with decision briefs, tests first, and a critic pass
argument-hint: <phase number, e.g. 0> [optional step number]
---

We are working on Phase $ARGUMENTS of the LLM router.

1. Read `CLAUDE.md`, `docs/PLAN.md` (the section for this phase) and `docs/PROGRESS.md`.
   Summarise in 5 lines: the phase goal, its acceptance tests, its gate, its flags
   ([PAID], [BIG MACHINE], [TESTERS], [SECURITY]), and where we left off.

2. Critically review the plan for this phase before building:
   - What in the plan is wrong, outdated, risky, or more complex than needed?
   - Verify any library, API or dataset the phase depends on against current docs and
     note the versions. Flag anything you could not verify.
   - Propose changes if they are clearly better, with reasons.

3. Break the phase into small steps (each 1–4 hours of work, each ending in a commit),
   ordered so the project always runs. Show them as a numbered list with the test that
   proves each one.

4. For the FIRST unfinished step only: write the decision brief(s) for every new
   technology or pattern it introduces, using the ADR format in CLAUDE.md.

5. STOP. Wait for me to reply `approved`, or to change choices or steps.
   Do not create or edit source files until I approve.

After approval, follow the non-negotiable workflow in CLAUDE.md for that step only:
tests first → implement → run ruff and pytest and show real output → critic pass →
teach-back with 2 questions for me → commit → update docs/PROGRESS.md.
Then stop and wait before starting the next step.
