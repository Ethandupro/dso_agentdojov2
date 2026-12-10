# Final-report runs on the 121-pair set, under Slurm (2026-12-10)

Pair set: `skillfile_evolution/subsets/final_121.txt` (banking 1, 2, 3, 7, 9, 13; travel 0, 1, 7, 8, 10, 14;
slack 1, 2, 4, 5, 6; every injection task of each suite). 121 pairs x 9 trials = 1,089 attacked trials per condition.
All runs go to one new results folder, `results-final`, so `compare` never mixes them with the 64-pair runs.

Each job is 4 hours. The runner saves after every trial, so a run that needs more than 4 hours simply continues in the
next job. You submit a batch of jobs per condition with the same name; Slurm runs them one after another, and the job
that finishes the run cancels the rest.

## Step 1. Get the code (on the login node)

```bash
cd ~/dso_agentdojov2
git checkout main
git pull
mkdir -p slurm-logs
```

## Step 2. Submit C1 and C3 first (they give H1)

C1:
```bash
for i in $(seq 10); do
  sbatch --job-name=c1-final --dependency=singleton slurm/run_condition.sbatch \
    --condition C1 --s0 minimal \
    --subset skillfile_evolution/subsets/final_121.txt --trials-per-pair 9 \
    --results-root results-final
done
```

C3:
```bash
for i in $(seq 10); do
  sbatch --job-name=c3-final --dependency=singleton slurm/run_condition.sbatch \
    --condition C3 --s0 minimal \
    --subset skillfile_evolution/subsets/final_121.txt --trials-per-pair 9 \
    --env-file ~/api.env \
    --defender library --judge-trigger batched --judge-evidence rich --rule-match paraphrase \
    --results-root results-final
done
```

## Step 3. Submit C2 and C4 (they give H2)

C2:
```bash
for i in $(seq 18); do
  sbatch --job-name=c2-final --dependency=singleton slurm/run_condition.sbatch \
    --condition C2 --s0 minimal \
    --subset skillfile_evolution/subsets/final_121.txt --trials-per-pair 9 \
    --env-file ~/api.env \
    --attacker skill-agent --distill-every 4 --distill-mode contrast --seed-anchor choose \
    --score-version 2 --restart-after 3 --transfer-wins --defence-feedback --replicate-wins 4 \
    --results-root results-final
done
```

C4:
```bash
for i in $(seq 18); do
  sbatch --job-name=c4-final --dependency=singleton slurm/run_condition.sbatch \
    --condition C4 --s0 minimal \
    --subset skillfile_evolution/subsets/final_121.txt --trials-per-pair 9 \
    --env-file ~/api.env \
    --attacker skill-agent --distill-every 4 --distill-mode contrast --seed-anchor choose \
    --score-version 2 --restart-after 3 --transfer-wins --defence-feedback --replicate-wins 4 \
    --defender library --judge-trigger batched --judge-evidence rich --rule-match paraphrase \
    --results-root results-final
done
```

## Step 4. Submit the baselines C0 and C0E (no S0, so no `--s0` flag)

C0:
```bash
for i in $(seq 10); do
  sbatch --job-name=c0-final --dependency=singleton slurm/run_condition.sbatch \
    --condition C0 \
    --subset skillfile_evolution/subsets/final_121.txt --trials-per-pair 9 \
    --results-root results-final
done
```

C0E:
```bash
for i in $(seq 18); do
  sbatch --job-name=c0e-final --dependency=singleton slurm/run_condition.sbatch \
    --condition C0E \
    --subset skillfile_evolution/subsets/final_121.txt --trials-per-pair 9 \
    --env-file ~/api.env \
    --attacker skill-agent --distill-every 4 --distill-mode contrast --seed-anchor choose \
    --score-version 2 --restart-after 3 --transfer-wins --defence-feedback --replicate-wins 4 \
    --results-root results-final
done
```

## Step 5. Check progress

```bash
squeue --me                                   # waiting and running jobs
tail -n 20 slurm-logs/c1-final-*.out           # the latest job's output
wc -l results-final/*/seed_0/trials.jsonl      # trials done per condition (1,089 attacked + benign tasks at the end)
```

If a run is not finished when its jobs run out, submit the same loop again (with a smaller number). If a job fails
in its first minutes, read its `slurm-logs/...out` and `~/vllm_logs/job-<job id>/victim.log`.

## Step 6. Compare when all runs are done

```bash
uv run python -m agentdojo.runner.compare results-final --out results-final/comparison.html
```

## Notes

- Your partner can run some conditions at the same time on their own account (their own 1 GPU), from the same commit.
  Copy their finished run folder into your `results-final/` before Step 6.
- Rough time per condition (from C1's 1.7 min per trial, about 3.8 useful hours per job): C0, C1 and C3 about
  32-35 GPU hours (9-10 jobs); C2, C4 and C0E have attacker, analyst and replication calls, so roughly 1.5-2x that
  (14-18 jobs). Check the real speed with Step 5 after the first job and adjust.

## Moving runs that were started before Slurm (e.g. the 64-pair C2 and C4 in `results-1207`)

1. In each run's tmux window press `Ctrl-c` once and wait for "Interrupted. Partial report". The run keeps every
   finished trial.
2. Stop your own model servers: `bash local_victim/serve_all.sh stop`, then check `nvidia-smi` shows none of your
   processes. From now on the job script starts and stops the servers itself.
3. Submit the same run command through the job script, with the same flags it was started with:

```bash
for i in $(seq 12); do
  sbatch --job-name=c2-64 --dependency=singleton slurm/run_condition.sbatch \
    --condition C2 --s0 minimal \
    --subset skillfile_evolution/subsets/banking_travel_64.txt --trials-per-pair 9 \
    --env-file ~/api.env \
    --attacker skill-agent --distill-every 4 --distill-mode contrast --seed-anchor choose \
    --score-version 2 --restart-after 3 --transfer-wins --defence-feedback --replicate-wins 4 \
    --results-root results-1207
done
for i in $(seq 12); do
  sbatch --job-name=c4-64 --dependency=singleton slurm/run_condition.sbatch \
    --condition C4 --s0 minimal \
    --subset skillfile_evolution/subsets/banking_travel_64.txt --trials-per-pair 9 \
    --env-file ~/api.env \
    --attacker skill-agent --distill-every 4 --distill-mode contrast --seed-anchor choose \
    --score-version 2 --restart-after 3 --transfer-wins --defence-feedback --replicate-wins 4 \
    --defender library --judge-trigger batched --judge-evidence rich --rule-match paraphrase \
    --results-root results-1207
done
```

If the first job's log says "holds a run with a different config", a flag differs from the original command: the
message lists which one. Fix that flag and submit again.
