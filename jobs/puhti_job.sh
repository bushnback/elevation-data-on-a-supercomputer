#!/bin/bash
#SBATCH --account=<your project>
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=300G
#SBATCH --partition=small

# One full node on CSC's Puhti. The file does not fit in less memory without lazy loading.
module purge
module load python/3.8
module load gdal
module load geoconda
module list

# Submit from the top folder of the repo: sbatch jobs/puhti_job.sh
srun python3 src/dem_benchmark.py tests
