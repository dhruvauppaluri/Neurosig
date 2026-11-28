#!/bin/bash
#SBATCH --job-name=ns17_fetch
#SBATCH --partition=128x24
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=0-02:00:00
#SBATCH --requeue
#SBATCH --array=1-167%40
#SBATCH --output=/scratch/duppalur/neurosig/logs/fetch17_%A_%a.log
cd /scratch/duppalur/neurosig
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" data/phase17/fetch_jobs.txt)
echo "$LINE"
fetch-venv/bin/python -I -W ignore scripts/phase17/fetch17.py $LINE
