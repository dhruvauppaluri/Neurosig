#!/bin/bash
#SBATCH --job-name=ns16_b1
#SBATCH --partition=128x24
#SBATCH --cpus-per-task=6
#SBATCH --mem=8G
#SBATCH --time=0-12:00:00
#SBATCH --requeue
#SBATCH --array=1-96%24
#SBATCH --output=/mnt/beegfs/cluster/scratch/duppalur/neurosig/logs/b1_%A_%a.log
cd /mnt/beegfs/cluster/scratch/duppalur/neurosig
export NS16_CKPT=/mnt/beegfs/cluster/scratch/duppalur/neurosig/ckpt OMP_NUM_THREADS=6 PYTHONUNBUFFERED=1
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" jobs/b1.txt)
echo "$LINE"
/mnt/beegfs/cluster/scratch/duppalur/neurosig/dl-venv/bin/python -W ignore $LINE
