NEUROSIG-BF-5. Follow-up prompt 4 only: build the NeuroSig Brain Factory adversarial stress-test suite.

Worktree: /workspace/exec-infra/worktrees/r2d2-neurosig-bf-5
Base: 527e677eed788a9f545a13ca823c73122c439e8d, the verified kinematics commit.
Lead spec: /workspace/exec-infra/runs/NEUROSIG-BF-5/spec.md
Brief follow-up 4: /workspace/exec-infra/runs/NEUROSIG-BF-1/brain-factory-brief.md, section "Follow-up prompt 4".

Inspect the repository before writing code. Reuse the existing generator, frozen real detector, AmplitudeLocalizer smoke path, and factory ridge decoder. Do not rewrite detection, localization, or decoding.

Keep the default generator reproducible against 527e677. Put new stress controls behind an explicit stress setting. Do not load the locked real test split. Large dataset downloads are allowed if needed, but this phase should not need the locked test. Do not install large dependencies. Prefer the existing calibration virtualenv at /workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv.

Sweep the factors in the spec, one at a time, plus the three declared combinations. Use at least seeds 21, 5, and 11. Include spike-free null controls and baseline-subtraction checks. Use the breaking-point thresholds in the spec, and do not change them after seeing results. Label synthetic results as simulator-dependent.

If a factor cannot be varied, record it as not run and say why. Do not invent a result.

Do not start the dashboard. Do not rewrite RTL, FPGA, or formal verification. Do not overwrite existing reports.

Create branch r2d2/neurosig-brain-factory-5 from 527e677. Commit the work and push only that branch.
Do not merge. Do not push to main. Do not write PR #8. Do not open a pull request.

Write the builder report to .neurosig-bf-5/builder-report.md. Do not mark the work verified.
