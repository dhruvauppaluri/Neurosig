#!/bin/bash
#SBATCH --job-name=ns16_b2dev
#SBATCH --partition=128x24
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=0-12:00:00
#SBATCH --requeue
#SBATCH --array=1-288%14
#SBATCH --output=/mnt/beegfs/cluster/scratch/duppalur/neurosig/logs/b2dev_%A_%a.log
cd /mnt/beegfs/cluster/scratch/duppalur/neurosig
export NS16_CKPT=/mnt/beegfs/cluster/scratch/duppalur/neurosig/ckpt OMP_NUM_THREADS=12 PYTHONUNBUFFERED=1
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" jobs/b2dev.txt)
echo "$LINE"
/mnt/beegfs/cluster/scratch/duppalur/neurosig/dl-venv/bin/python -W ignore $LINE
