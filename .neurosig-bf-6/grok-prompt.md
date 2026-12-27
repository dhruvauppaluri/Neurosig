NEUROSIG-BF-6. Follow-up prompt 5 only: build the NeuroSig Brain Factory dashboard.

Worktree: /workspace/exec-infra/worktrees/r2d2-neurosig-bf-6
Base: 1df0d8ab6d9901f2a2fc6c9362501ff61dbdb6a5, the verified stress-test commit.
Lead spec: /workspace/exec-infra/runs/NEUROSIG-BF-6/spec.md
Brief follow-up 5: /workspace/exec-infra/runs/NEUROSIG-BF-1/brain-factory-brief.md, section "Follow-up prompt 5".

Inspect the existing viz/ frontend, viz/sim server, event schema, BrainScene, WaveformPanel, and tests before writing code. Reuse what fits. Do not break the existing synthetic, neuropixels, and hybrid viewer modes unless you explain the migration and update tests.

The Python Brain Factory remains the source of truth. Call the existing generator and the frozen detector, localizer, and factory ridge decoder. Do not write a second simulator, and do not rewrite detection, localization, or decoding.

Primary anatomy is a mouse brain in Allen CCF-style coordinates. The existing brain.glb is a stylized human-looking mesh. Do not present it as a mouse brain. Registered Allen region meshes are not in this commit, so use clearly labeled simplified region volumes and do not imply atlas registration.

Do not base this work on claude/dreamy-clarke-jsrnvb, and do not merge that branch.

Keep the default generator reproducible against 1df0d8a. Do not load the locked real test split. If a requested behavior mode is not produced by the existing generator, mark it unavailable and say why. Do not invent a trace.

Do not install dependencies. fastapi, uvicorn, and websockets were missing from the calibration virtualenv, and viz/web/node_modules was absent. If the dashboard needs those installed, or any other install, stop and report that instead of installing them.

Provide screenshots or a short recorded demo and the exact run commands. Record test commands and exit codes. A skipped test is not a pass.

Do not rewrite RTL, FPGA, or formal verification. Do not overwrite existing reports.

Create branch r2d2/neurosig-brain-factory-6 from 1df0d8a. Commit the work and push only that branch.
Do not merge. Do not push to main. Do not write PR #8. Do not open a pull request.

Write the builder report to .neurosig-bf-6/builder-report.md. Do not mark the work verified.
