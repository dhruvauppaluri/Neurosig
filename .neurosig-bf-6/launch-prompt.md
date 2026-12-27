NEUROSIG-BF-6. Follow-up prompt 5 only: build the NeuroSig Brain Factory dashboard.

Worktree: /workspace/exec-infra/worktrees/r2d2-neurosig-bf-6
Base: 1df0d8ab6d9901f2a2fc6c9362501ff61dbdb6a5, the verified stress-test commit.

Read these copies in this worktree before writing code:
- .neurosig-bf-6/spec.md
- .neurosig-bf-6/brain-factory-brief.md, section "Follow-up prompt 5"
- .neurosig-bf-6/grok-prompt.md

The copies match the lead spec and prompt. Do not depend on paths under /workspace/exec-infra/runs/.

Inspect the existing viz/ frontend, viz/sim server, event schema, BrainScene, WaveformPanel, and tests before writing code. Reuse what fits. Do not break the existing synthetic, neuropixels, and hybrid viewer modes unless you explain the migration and update tests.

The Python Brain Factory remains the source of truth. Call the existing generator and the frozen detector, localizer, and factory ridge decoder. Do not write a second simulator, and do not rewrite detection, localization, or decoding.

Primary anatomy is a mouse brain in Allen CCF-style coordinates. The existing brain.glb is a stylized human-looking mesh. Do not present it as a mouse brain. Registered Allen region meshes are not in this commit, so use clearly labeled simplified region volumes and do not imply atlas registration.

Do not base this work on claude/dreamy-clarke-jsrnvb, and do not merge, cherry-pick, or copy that branch.

Keep the default generator reproducible against 1df0d8a. Do not load the locked real test split. If a requested behavior mode is not produced by the existing generator, mark it unavailable and say why. Do not invent a trace.

Do not install dependencies. fastapi, uvicorn, and websockets were missing from the calibration virtualenv, and viz/web/node_modules was absent. If the dashboard needs those installed, or any other install, stop and report that instead of installing them. A check that cannot run without an install is not a pass. Record that the check did not run.

Provide screenshots or a short recorded demo and the exact run commands, if those can be produced without installing dependencies. Record test commands and exit codes. A skipped test is not a pass.

Do not rewrite RTL, FPGA, or formal verification. Do not overwrite BF-1 through BF-5 reports.

Create branch r2d2/neurosig-brain-factory-6 from 1df0d8ab6d9901f2a2fc6c9362501ff61dbdb6a5. Commit the dashboard work and push only that branch.
Do not commit virtual environments, caches, node_modules, or large downloaded dataset files. Commit source, tests, screenshots or demo if produced, and the builder report.
Do not merge. Do not push to main. Do not write PR #8. Do not open a pull request. Do not force-push.

Write the builder report to .neurosig-bf-6/builder-report.md. Separate measured results, assumptions, unavailable modes, and checks that did not run. Include files changed, commands, and exit codes. Do not fabricate results. Do not mark the work verified. Do not launch another coding agent. Do not resume Optiver.
