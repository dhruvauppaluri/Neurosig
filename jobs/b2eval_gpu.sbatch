#!/bin/bash
#SBATCH --job-name=ns16_b2eval_gpu
#SBATCH --partition=96x24gpu4
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --array=1-3%3
#SBATCH --output=/mnt/beegfs/cluster/scratch/duppalur/neurosig/logs/b2eval_%A_%a.log
cd /mnt/beegfs/cluster/scratch/duppalur/neurosig
export NS16_CKPT=/mnt/beegfs/cluster/scratch/duppalur/neurosig/ckpt OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 NS16_DEVICE=cuda
LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" jobs/b2eval.txt)
echo "$LINE"
/mnt/beegfs/cluster/scratch/duppalur/neurosig/gpu-venv/bin/python -W ignore $LINE
