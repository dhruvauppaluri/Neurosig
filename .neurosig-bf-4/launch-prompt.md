NEUROSIG-BF-4. Follow-up prompt 3 only: extend the NeuroSig Brain Factory behavior model from IBL wheel/paw movement toward continuous limb kinematics.

Worktree: /workspace/exec-infra/worktrees/r2d2-neurosig-bf-4
Base: c5a9b7fec7c4ceb90a580be158b79b31107f6d60, the verified latent-dynamics commit.

Read these copies in this worktree before writing code:
- .neurosig-bf-4/spec.md
- .neurosig-bf-4/brain-factory-brief.md, section "Follow-up prompt 3"
- .neurosig-bf-4/grok-prompt.md

The copies match the lead spec and brief. Do not depend on paths under /workspace/exec-infra/runs/.

Inspect the repository before writing code. The current behavior path is the placeholder in edge/simfactory/latent.py. Spikes still go through the existing forward model.

Reuse the cached recordings at /workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/data/neuropixels/bf2_calibration/. If that path cannot be read from this session, copy the cache into this worktree under data/, which is gitignored, and use the copy. Large dataset downloads are allowed if needed. Dhruva cleared large dataset downloads, so the brief sentences that say not to download a large dataset without asking first do not apply. Do not download or load the locked test split. Do not install large dependencies. Prefer the existing calibration virtualenv at /workspace/exec-infra/worktrees/r2d2-neurosig-bf-2/.venv.

Keep the default generator reproducible against c5a9b7f unless the spec says otherwise. Put the kinematics behavior behind an explicit option unless a measured comparison shows the default must change. If the default changes, say so and show the difference.

Keep exact neuron identity, position, waveform, and spike ground truth. Do not merge monkey Utah-array data into mouse Neuropixels waveform or noise priors.

Use IBL wheel position and velocity, and licking, from the existing cache where those files exist. Paw pose and IBL pupil are not in that cache. If paw pose, pupil, MC_Maze, or Area2_Bump cannot be loaded, record that signal as not run and say why. Do not invent a measured trace.

Steinmetz wheel, lick, and pupil may be used as additional mouse behavior, with units recorded. Handle the Steinmetz wheel conversion attribute explicitly, or record the scale mismatch. Do not hide it.

If monkey benchmark data is used, keep it separate and document species, recording modality, brain-area, and task differences.

Generate sessions where a latent movement state precedes and drives population activity, with preparatory and movement phases. Fit any estimated kinematics parameters from the calibration split only. Compare on validation sessions. Keep the locked real test split untouched.

Decode wheel, paw, or hand velocity from synthetic spikes and compare structure with held-out real data, not only the headline score. If a comparison cannot be computed, record it as not run and say why. Report compute cost and failure modes.

Do not start stress tests or the dashboard. Do not rewrite RTL, FPGA, formal verification, localization, or decoding. Do not overwrite existing reports.

Create branch r2d2/neurosig-brain-factory-4 from c5a9b7fec7c4ceb90a580be158b79b31107f6d60. Commit the kinematics work and push only that branch.
Do not commit virtual environments, caches, or large downloaded dataset files. Commit source, tests, and the builder report.
Do not merge. Do not push to main. Do not write PR #8. Do not open a pull request. Do not force-push.

Write the builder report to .neurosig-bf-4/builder-report.md. Separate measured comparisons, assumptions, signals that were not run, and failure modes. Include files changed, commands, exit codes, and test results. Do not fabricate results. Do not mark the work verified. Do not launch another coding agent. Do not resume Optiver.
