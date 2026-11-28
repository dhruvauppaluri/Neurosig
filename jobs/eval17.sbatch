#!/bin/bash
#SBATCH --job-name=ns17_eval
#SBATCH --partition=96x24gpu4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=0-12:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/duppalur/neurosig/logs/eval17_%A_%a.log
cd /scratch/duppalur/neurosig
export NS17_CKPT=/scratch/duppalur/neurosig/ckpt/p17 NS17_DEVICE=cuda PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
S=$(sed -n "${SLURM_ARRAY_TASK_ID}p" $LIST)
gpu-venv/bin/python -W ignore scripts/phase17/eval17.py run $S
