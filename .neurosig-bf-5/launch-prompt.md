NEUROSIG-BF-5. Follow-up prompt 4 only: build the NeuroSig Brain Factory adversarial stress-test suite.

Worktree: /workspace/exec-infra/worktrees/r2d2-neurosig-bf-5
Base: 527e677eed788a9f545a13ca823c73122c439e8d, the verified kinematics commit.

Read these copies in this worktree before writing code:
- .neurosig-bf-5/spec.md
- .neurosig-bf-5/brain-factory-brief.md, section "Follow-up prompt 4"
- .neurosig-bf-5/grok-prompt.md

The copies match the lead spec and brief. Do not depend on paths under /workspace/exec-infra/runs/.

Inspect the repository before writing code. Reuse the existing generator, frozen real detector, AmplitudeLocalizer smoke path, and factory ridge decoder. Do not rewrite detection, localization, or decoding.

Keep the default generator reproducible against 527e677. Put new stress controls behind an explicit stress setting that the default path does not use.

Large dataset downloads are allowed if needed, but this phase should not need the locked test. Dhruva cleared large dataset downloads. Do not download or load the locked test split. Do not install large dependencies. Prefer the existing calibration virtualenv at /workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv.

Sweep the factors in the spec, one at a time, plus the three declared combinations: low SNR with correlated noise; drift with dead channels; spike overlap with waveform similarity. Use at least seeds 21, 5, and 11. Record every seed and the configuration. Include spike-free null controls and baseline-subtraction checks. A null window must contain no ground-truth spike. Use the breaking-point thresholds in the spec, and do not change them after seeing results. Label synthetic results as simulator-dependent. Do not call synthetic localization error real-data accuracy.

If a factor cannot be varied without rewriting the generator contract, record it as not run and say why. Do not invent a sweep or a result.

For each subsystem, recommend the smallest hardware or algorithm change that addresses its first breaking point. Label the recommendation as a recommendation. Do not implement it, and do not change an approved hardware/software interface.

Keep exact neuron identity, position, waveform, and spike ground truth in generated sessions.

Do not start the dashboard. Do not rewrite RTL, FPGA, or formal verification. Do not overwrite BF-1, BF-2, BF-3, or BF-4 reports.

Create branch r2d2/neurosig-brain-factory-5 from 527e677eed788a9f545a13ca823c73122c439e8d. Commit the stress-test work and push only that branch.
Do not commit virtual environments, caches, or large downloaded dataset files. Commit source, tests, and the builder report.
Do not merge. Do not push to main. Do not write PR #8. Do not open a pull request. Do not force-push.

Write the builder report to .neurosig-bf-5/builder-report.md. Separate measured results, assumptions, factors that were not run, and failure modes. Include files changed, commands, exit codes, and test results. Do not fabricate results. Do not mark the work verified. Do not launch another coding agent. Do not resume Optiver.
