#!/bin/bash
#SBATCH --job-name=ns17_prep
#SBATCH --partition=128x24
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=0-02:00:00
#SBATCH --array=1-199%40
#SBATCH --output=/scratch/duppalur/neurosig/logs/prep17_%A_%a.log
cd /scratch/duppalur/neurosig
S=$(sed -n "${SLURM_ARRAY_TASK_ID}p" data/phase17/prep_jobs.txt)
OMP_NUM_THREADS=2 dl-venv/bin/python -W ignore -m edge.phase17.prep17 $S
