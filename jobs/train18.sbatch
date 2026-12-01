#!/bin/bash
#SBATCH --job-name=ns18
#SBATCH --partition=96x24gpu4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=1-04:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/duppalur/neurosig/logs/train18_%x_%j.log
# Phase 18 backup trainer on the P100 (RUN=main_s0|main_s1|scale50|scale25). Resumes from $NS18_CKPT.
cd /scratch/duppalur/neurosig
export NS18_CKPT=/scratch/duppalur/neurosig/ckpt/p18 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
gpu-venv/bin/python -W ignore scripts/phase18/train18.py $RUN
