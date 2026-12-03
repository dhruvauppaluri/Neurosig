#!/bin/bash
#SBATCH --job-name=ns18_evalc
#SBATCH --partition=128x24
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/duppalur/neurosig/logs/eval18c_%A_%a.log
# Phase 18 evaluation on CPU, one session per array task: sbatch --array=1-N%11 --export=ALL,LIST=<file> jobs/eval18_cpu.sbatch
cd /scratch/duppalur/neurosig
export NS18_CKPT=/scratch/duppalur/neurosig/ckpt/p18 NS18_DEVICE=cpu PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
S=$(sed -n "${SLURM_ARRAY_TASK_ID}p" $LIST)
date; dl-venv/bin/python -W ignore scripts/phase18/eval18.py run $S; echo "SESSION $S exit $? at $(date)"
