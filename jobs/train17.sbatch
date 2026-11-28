#!/bin/bash
#SBATCH --job-name=ns17_train
#SBATCH --partition=96x24gpu4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=1-02:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/duppalur/neurosig/logs/train17_%x_%j.log
cd /scratch/duppalur/neurosig
export NS17_CKPT=/scratch/duppalur/neurosig/ckpt/p17 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
gpu-venv/bin/python -W ignore scripts/phase17/train17.py $RUN $EXTRA
