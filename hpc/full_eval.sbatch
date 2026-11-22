#!/bin/bash
# Full evaluation on Wulver: every system, all 10 conversations, scores and significance vs flat.
#   sbatch --account=<PI_UCID> hpc/full_eval.sbatch
#   sbatch --account=<PI_UCID> --export=ALL,OLLAMA_MODEL=qwen2.5-14b-16k,RUN_NAME=qwen14b \
#          --gres=gpu:a100_20g:1 hpc/full_eval.sbatch                     # the 14B model
# ~19,900 answers (1,986 questions x the 10 systems in run_full_eval.SYSTEMS). Generation resumes, so if the
# job hits its time limit, submit it again and it continues. Results: flat_rag_baseline/results/$RUN_NAME/
#SBATCH --job-name=locomo-eval
#SBATCH --partition=gpu
#SBATCH --qos=standard
#SBATCH --gres=gpu:a100_10g:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=logs/full_eval_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export OLLAMA_MODEL=${OLLAMA_MODEL:-qwen2.5-7b-16k}
RUN_NAME=${RUN_NAME:-full_eval}
source hpc/ollama_env.sh
start_ollama
cd flat_rag_baseline
../.venv/bin/python run_full_eval.py --run-name "$RUN_NAME"
