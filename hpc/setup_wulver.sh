#!/bin/bash
# One-time setup on Wulver. Run it inside an interactive job, not on the login node (NJIT asks that
# container work stay off login nodes):
#   srun --partition=gpu --qos=standard --account=<PI_UCID> --gres=gpu:a100_10g:1 --time=00:59:00 --pty bash
#   cd temporal-graph-memory-agent && bash hpc/setup_wulver.sh
# Afterwards: Python venv in .venv, the Ollama image in ~/containers, qwen2.5 7B and 14B in $OLLAMA_MODELS.
set -euo pipefail
cd "$(dirname "$0")/.."
source hpc/ollama_env.sh

# 1. Python environment (the project uses Python 3.12 locally)
if [ ! -d .venv ]; then
    module load Python/3.12 2>/dev/null || module load python 2>/dev/null \
        || echo "no Python module loaded; using $(python3 --version). 'module spider Python' lists versions."
    python3 -m venv .venv
    .venv/bin/pip install -q --upgrade pip
    .venv/bin/pip install -q -r flat_rag_baseline/requirements.txt
    .venv/bin/python -c "import nltk" && echo "python env ok"
fi

# 2. Ollama container image (pinned version)
mkdir -p "$(dirname "$OLLAMA_SIF")"
[ -f "$OLLAMA_SIF" ] || apptainer pull "$OLLAMA_SIF" "docker://ollama/ollama:$OLLAMA_VERSION"

# 3. Models
start_ollama
make_16k_model qwen2.5:7b qwen2.5-7b-16k
make_16k_model qwen2.5:14b qwen2.5-14b-16k
ol list

# 4. The flat TF-IDF store (results/ is not in git)
(cd flat_rag_baseline && [ -f data/locomo_turns_all.csv ] && ../.venv/bin/python flat_store.py --embedder tfidf)
echo "setup done; next: sbatch --account=<PI_UCID> hpc/fit_test.sbatch"
