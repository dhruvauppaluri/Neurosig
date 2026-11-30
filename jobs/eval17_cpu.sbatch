#!/bin/bash
#SBATCH --job-name=ns17_evalc
#SBATCH --partition=128x24
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/duppalur/neurosig/logs/eval17c_%A_%a.log
# CPU fallback for eval17.sbatch (the only GPU node was fully held by another user's long jobs).
cd /scratch/duppalur/neurosig
export NS17_CKPT=/scratch/duppalur/neurosig/ckpt/p17 NS17_DEVICE=cpu PYTHONUNBUFFERED=1 OMP_NUM_THREADS=12
S=$(sed -n "${SLURM_ARRAY_TASK_ID}p" $LIST)
dl-venv/bin/python -W ignore scripts/phase17/eval17.py run $S
