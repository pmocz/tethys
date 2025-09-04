#!/usr/bin/bash
#SBATCH --job-name=tethys
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --partition gpu
#SBATCH --constraint=h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=80G
#SBATCH --time=00-00:10

module purge
module load python/3.11

export PYTHONUNBUFFERED=TRUE

source $VENVDIR/tethys-venv/bin/activate

srun python tethys.py --res=2
