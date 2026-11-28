"""Phase 16 Part B: Slurm job lists for the UCSC Hummingbird cluster (run on the login node; submits nothing itself).

Usage: python edge/phase16/hb_jobs.py <stage> [gpu <first>-<last>]  -> writes <root>/jobs/<stage>[_gpu].txt/.sbatch
  'gpu a-b' writes a P100 array (partition 96x24gpu4, gpu-venv: torch 2.14.1+cu126, the newest build with sm_60)
  over lines a..b of the stage's line list (used for the shared-model lines).
  stages: b1 (all 32 mice x 3 tasks), b2dev (pmlr + dp15 + shared gru/tfm LOMO on the 24 dev mice),
          b2eval (pmlr + dp15 for secondary/locked, shared 'eval' per task)
Each array task runs one line; every script resumes from its own checkpoints, so a requeued or re-submitted task
continues instead of restarting. Results stay in <root>/reports/phase16/decode and are pulled back with rsync.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ("SG_sf5", "DG_orientation8", "NS_image118")
PY = f"{ROOT}/dl-venv/bin/python"
RES = {"b1": (6, "8G", "0-12:00:00", 24), "b2dev": (12, "16G", "0-12:00:00", 14), "b2eval": (12, "24G", "1-00:00:00", 8)}


def lines(stage):
    r = json.loads((ROOT / "reports/phase16/decode_rule.json").read_text())
    M = r["mice"]
    if stage == "b1":
        mice = M["dev"] + M["secondary_reused"] + M["locked"]
        big = [f"scripts/phase16/within16.py run {m} {t}" for t in ("NS_image118", "SG_sf5") for m in mice]
        return big + [f"scripts/phase16/within16.py run {m} DG_orientation8" for m in mice]
    if stage == "b2dev":
        out = [f"scripts/phase16/calib16.py shared {m} {t} {k}" for k in ("gru", "tfm") for t in TASKS for m in M["dev"]]
        out += [f"scripts/phase16/calib16.py dp15 {m} {t}" for t in TASKS for m in M["dev"]]
        out += [f"scripts/phase16/calib16.py pmlr {m} {t}" for t in TASKS for m in M["dev"]]
        return out
    ev = M["secondary_reused"] + M["locked"]
    return ([f"scripts/phase16/calib16.py shared eval {t}" for t in TASKS] + [f"scripts/phase16/calib16.py dp15 {m} {t}" for t in TASKS for m in ev]
            + [f"scripts/phase16/calib16.py pmlr {m} {t}" for t in TASKS for m in ev])


def main(stage, gpu=None):
    L = lines(stage); cpus, mem, tl, conc = RES[stage]
    jd = ROOT / "jobs"; jd.mkdir(exist_ok=True); (ROOT / "logs").mkdir(exist_ok=True)
    (jd / f"{stage}.txt").write_text("\n".join(L) + "\n")
    part, py, extra, arr, name = "128x24", PY, "", f"1-{len(L)}%{conc}", stage
    if gpu:
        cpus, conc = 4, 3
        part, py, name = "96x24gpu4", f"{ROOT}/gpu-venv/bin/python", f"{stage}_gpu"
        extra = "#SBATCH --gres=gpu:1\n"; arr = f"{gpu}%{conc}"
    (jd / f"{name}.sbatch").write_text(f"""#!/bin/bash
#SBATCH --job-name=ns16_{name}
#SBATCH --partition={part}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={tl}
#SBATCH --requeue
{extra}#SBATCH --array={arr}
#SBATCH --output={ROOT}/logs/{stage}_%A_%a.log
cd {ROOT}
export NS16_CKPT={ROOT}/ckpt OMP_NUM_THREADS={cpus} PYTHONUNBUFFERED=1{" NS16_DEVICE=cuda" if gpu else ""}
LINE=$(sed -n "${{SLURM_ARRAY_TASK_ID}}p" jobs/{stage}.txt)
echo "$LINE"
{py} -W ignore $LINE
""")
    print(name, len(L), "tasks", arr)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "gpu" else None)
