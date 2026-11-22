# Source this inside a Wulver job (sbatch or srun --pty): starts a private Ollama server on the job's GPU.
#   source hpc/ollama_env.sh && start_ollama
# Ollama runs from the official container image through Apptainer (NJIT's supported way to run containers;
# no root needed). Same version as the team's laptops, so answers are comparable.

OLLAMA_VERSION=0.40.16
export OLLAMA_SIF=${OLLAMA_SIF:-$HOME/containers/ollama_${OLLAMA_VERSION}.sif}
# Model weights are ~5 GB (7B) and ~9 GB (14B). Point this at your project space if $HOME is short on quota.
export OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/ollama_models}
# One port per job, so two jobs on the same node never share a server.
export OLLAMA_HOST=127.0.0.1:$((20000 + ${SLURM_JOB_ID:-0} % 20000))
export OLLAMA_BASE_URL=http://$OLLAMA_HOST/v1   # read by generate_answers.py (.env does not override it)
export LLM_PROVIDER=ollama

command -v apptainer >/dev/null 2>&1 || module load apptainer 2>/dev/null || module load Apptainer 2>/dev/null
command -v apptainer >/dev/null 2>&1 || { echo "apptainer not found: try 'module spider apptainer'" >&2; return 1; }

ol() { apptainer exec --nv "$OLLAMA_SIF" ollama "$@"; }

start_ollama() {
    [ -f "$OLLAMA_SIF" ] || { echo "no $OLLAMA_SIF; run hpc/setup_wulver.sh first" >&2; return 1; }
    mkdir -p "$OLLAMA_MODELS" logs
    apptainer exec --nv "$OLLAMA_SIF" ollama serve > "logs/ollama_${SLURM_JOB_ID:-local}.log" 2>&1 &
    OLLAMA_PID=$!
    trap 'kill $OLLAMA_PID 2>/dev/null' EXIT
    for _ in $(seq 60); do
        curl -sf "http://$OLLAMA_HOST/api/tags" >/dev/null && { echo "ollama $OLLAMA_VERSION up on $OLLAMA_HOST"; return 0; }
        sleep 2
    done
    echo "ollama did not start; see logs/ollama_${SLURM_JOB_ID:-local}.log" >&2
    return 1
}

# Pull a base model and build the team's 16k-context variant from it (same recipe as ../Modelfile).
make_16k_model() {  # make_16k_model qwen2.5:7b qwen2.5-7b-16k
    ol pull "$1" && printf 'FROM %s\nPARAMETER num_ctx 16384\n' "$1" > "/tmp/Modelfile_$2_$$" \
        && ol create "$2" -f "/tmp/Modelfile_$2_$$" && rm -f "/tmp/Modelfile_$2_$$"
}
