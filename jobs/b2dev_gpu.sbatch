#!/bin/bash
#SBATCH --job-name=ns16_b2dev_gpu
#SBATCH --partition=96x24gpu4
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-12:00:00
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --array=8-144%3
#SBATCH --output=/mnt/beegfs/cluster/scratch/duppalur/neurosig/logs/b2dev_%A_%a.log
cd /mnt/beegfs/cluster/scratch/duppalur/neurosig
export NS16_CKPT=/mnt/beegfs/cluster/scratch/duppalur/neurosig/ckpt OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 NS16_DEVICE=cuda
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" jobs/b2dev.txt)
echo "$LINE"
/mnt/beegfs/cluster/scratch/duppalur/neurosig/gpu-venv/bin/python -W ignore $LINE
