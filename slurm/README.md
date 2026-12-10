# Running on MIT ORCD Engaging

Job scripts for the [Engaging](https://orcd-docs.mit.edu/getting-started/) cluster (Slurm). Training is CPU
only, so everything here uses CPU partitions. These scripts have not been run on the cluster yet; start with
the test in step 2.

## 1. Set up (once)

Log in to https://orcd-ood.mit.edu with MIT Kerberos once (this creates the account), then:

```bash
ssh USERNAME@orcd-login.mit.edu
git clone https://github.com/LeoWilder01/fpv-search.git && cd fpv-search
bash slurm/setup_env.sh        # conda env "fpv" (Python 3.11) + requirements + runs/slurm_logs/
```

## 2. Test (15-minute test partition)

```bash
sbatch -p mit_quicktest -t 15 slurm/run.sbatch python -m pytest -q
RUN=smoke sbatch -p mit_quicktest -t 15 slurm/train.sbatch --updates 2 --eval_every 2 --eval_seeds 2
squeue --me                               # state of your jobs
tail -f runs/slurm_logs/fpv-train_*.out   # one JSON line per update
```

## 3. Train

Always submit from the repo root.

```bash
sbatch slurm/train.sbatch                 # seed 0 -> runs/mappo_s0
sbatch --array=0-3 slurm/train.sbatch     # seeds 0..3 in parallel -> runs/mappo_s0 .. runs/mappo_s3
RUN=v5 sbatch slurm/train.sbatch --lr 1e-4   # other run name, extra train_mappo.py options
```

`mit_normal` stops a job after 12 hours. 2000 updates take about 7 hours at 13 s per update, plus the
evaluations every 50 updates. If a job is stopped, submit the same command again: the trainer continues from
`ckpt_last.pt` (saved every 10 updates). For longer runs use the preemptable partition, which requeues the
job by itself:

```bash
sbatch -p mit_preemptable --requeue -t 48:00:00 slurm/train.sbatch
```

After a restart the trainer may first print "another trainer is alive; waiting" for up to 15 minutes. That is
the heartbeat check of `train_mappo.py`, not an error.

## 4. Analysis

```bash
sbatch slurm/run.sbatch python scripts/comm_tests_v1.py --ckpts runs/mappo_s0/ckpt_2000.pt --opponents solo split
sbatch slurm/run.sbatch python scripts/eval_ckpt_v1.py --ckpts runs/mappo_s0/ckpt_2000.pt --opponent split
```

## 5. Afterwards

```bash
sacct -j JOBID -o JobID,State,Elapsed,ReqMem,MaxRSS --units=G   # used time and memory
scancel JOBID                                                    # stop a job
rsync -av USERNAME@orcd-login.mit.edu:fpv-search/runs/ runs/     # on your own computer: copy results back
```

The memory requests (16 GB for training, 32 GB for analysis) are first guesses; lower them once `MaxRSS`
is known. Home has 200 GB with backups; move large episode dumps to `~/orcd/scratch` (1 TB, no backup).
