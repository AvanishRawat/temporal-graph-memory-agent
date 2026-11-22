#!/bin/bash
# Do qwen2.5 7B and 14B fit on the a100_10g MIG slice (~9.5 GB usable)? Loads each model at two context
# sizes with a real answer prompt and reports how much of it sits in GPU memory and the speed.
#   sbatch --account=<PI_UCID> hpc/fit_test.sbatch
#   sbatch --account=<PI_UCID> --gres=gpu:a100_20g:1 hpc/fit_test.sbatch     # same test on the 20g slice
# Result: logs/fit_test_<jobid>.out (table at the end). 6 SU/hour on a100_10g; this takes ~10 minutes.
#SBATCH --job-name=ollama-fit
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/fit_test_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source hpc/ollama_env.sh
start_ollama
nvidia-smi -L
.venv/bin/python hpc/fit_check.py qwen2.5-7b-16k qwen2.5-14b-16k --ctx 16384 4096
