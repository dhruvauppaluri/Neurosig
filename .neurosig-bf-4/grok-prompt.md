NEUROSIG-BF-4. Follow-up prompt 3 only: extend the NeuroSig Brain Factory behavior model from IBL wheel/paw movement toward continuous limb kinematics.

Worktree: /workspace/exec-infra/worktrees/r2d2-neurosig-bf-4
Base: c5a9b7fec7c4ceb90a580be158b79b31107f6d60, the verified latent-dynamics commit.
Lead spec: /workspace/exec-infra/runs/NEUROSIG-BF-4/spec.md
Brief follow-up 3: /workspace/exec-infra/runs/NEUROSIG-BF-1/brain-factory-brief.md, section "Follow-up prompt 3".

Inspect the repository before writing code. The current behavior path is the placeholder in edge/simfactory/latent.py. Spikes still go through the existing forward model.

Reuse the cached recordings at /workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/data/neuropixels/bf2_calibration/. Large dataset downloads are allowed if needed. Do not download or load the locked test split. Do not install large dependencies. Prefer the existing calibration virtualenv at /workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv.

Keep the default generator reproducible against c5a9b7f unless the spec says otherwise. Keep exact neuron identity, position, waveform, and spike ground truth. Do not merge monkey Utah-array data into mouse Neuropixels waveform or noise priors.

If paw pose, pupil, MC_Maze, or Area2_Bump cannot be loaded, record that signal as not run and say why. Do not invent a measured trace.

Do not start stress tests or the dashboard. Do not rewrite RTL, FPGA, formal verification, localization, or decoding. Do not overwrite existing reports.

Create branch r2d2/neurosig-brain-factory-4 from c5a9b7f. Commit the work and push only that branch.
Do not merge. Do not push to main. Do not write PR #8. Do not open a pull request.

Write the builder report to .neurosig-bf-4/builder-report.md. Do not mark the work verified.
