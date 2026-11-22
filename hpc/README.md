# Running the evaluation on Wulver (NJIT HPC)

Wulver runs our local model (Ollama, `qwen2.5` 7B, optionally 14B) on an A100 slice, so the full
evaluation does not have to run on a laptop. Ollama comes from its official container image through
Apptainer, pinned to `0.40.16` (the version on our laptops).

## 1. Connect

1. Off campus, connect the NJIT VPN (GlobalProtect) first.
2. `ssh <ucid>@wulver.njit.edu`
3. Jobs are charged to a PI's account: every `sbatch` / `srun` below needs `--account=<PI_UCID>`.

## 2. One-time setup (~20 minutes, mostly downloads)

```bash
git clone https://github.com/AvanishRawat/temporal-graph-memory-agent.git
cd temporal-graph-memory-agent
mkdir -p logs        # Slurm writes job output here
srun --partition=gpu --qos=standard --account=<PI_UCID> --gres=gpu:a100_10g:1 --time=00:59:00 --pty bash
bash hpc/setup_wulver.sh
```

Makes `.venv`, pulls the Ollama image to `~/containers/`, pulls `qwen2.5:7b` and `qwen2.5:14b` and builds
the team's 16k-context variants (`qwen2.5-7b-16k`, `qwen2.5-14b-16k`), and builds the TF-IDF store.
Weights go to `$OLLAMA_MODELS` (default `~/ollama_models`, ~15 GB): set it to project space first if
your home quota is small. Copy `.env.example` to `.env`; on Wulver only `OLLAMA_MODEL` matters, the
server address comes from the job.

## 3. Does the model fit on the a100_10g slice?

```bash
sbatch --account=<PI_UCID> hpc/fit_test.sbatch                            # a100_10g (6 SU/h)
sbatch --account=<PI_UCID> --gres=gpu:a100_20g:1 hpc/fit_test.sbatch      # a100_20g (8 SU/h)
```

The end of `logs/fit_test_<jobid>.out` has one row per model and context size: how much of the model is in
GPU memory (`GPU share`; 100% = fits), tokens/s and seconds per answer.

Expected, from the model sizes (to be confirmed by the test): the slice has ~9.5 GB usable.
- 7B (4.7 GB weights + ~0.9 GB cache at 16k context): fits.
- 14B (9.0 GB weights + ~3.2 GB cache at 16k, ~0.8 GB at 4k): does not fit even at 4k, so part of it
  runs on the CPU. Use `a100_20g` for 14B.

Our prompts are ~10 retrieved turns (well under 2k tokens), so `num_ctx` 4096 would lose nothing, but
16k is what all existing results used.

## 4. Full evaluation

```bash
sbatch --account=<PI_UCID> hpc/full_eval.sbatch           # 7B, all systems, all 10 conversations
sbatch --account=<PI_UCID> --gres=gpu:a100_20g:1 \
       --export=ALL,OLLAMA_MODEL=qwen2.5-14b-16k,RUN_NAME=qwen14b hpc/full_eval.sbatch
```

Runs `flat_rag_baseline/run_full_eval.py` (see its docstring). Results land in
`flat_rag_baseline/results/<RUN_NAME>/`: `scores.md` (F1/BLEU-1 by category), `significance.md`
(each system vs flat, paired bootstrap + Wilcoxon). If the job runs out of time, submit it again: it
picks up where it stopped.

## Notes

- One MIG slice per job (`a100_10g:2` is not supported).
- Run nothing heavy on the login node; use `srun --pty` or `sbatch`.
- Help: hpc@njit.edu. Docs: https://hpc.njit.edu/MIG/job-submission-and-su-charges/
