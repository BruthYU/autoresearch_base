# autoresearch contact probe

This is an autonomous research loop for improving a lightweight protein contact probe.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (for example `jul14`). Use a fresh branch name such as `autoresearch/contact-probe-<tag>`.
2. **Create the branch**: branch from the current baseline before making experimental edits.
3. **Read the in-scope files**:
   - `README.md` — repository context.
   - `prepare.py` — fixed data, prepared ESMC attention features, and evaluation utilities. Do not modify.
   - `train.py` — the file you modify. Probe architecture, layer choice, optimizer, sampling, and training loop are fair game.
4. **Verify data exists**: run `python prepare.py` if `protein_data/full/feature_index.json` is missing. This copies existing prepared contact-probe data and features; it should not download or re-extract features by default.
5. **Check result tracking**: `train.py` appends one row per completed run to `results.tsv`. If the file is missing, the first run creates it with a header.
6. **Confirm and go**: confirm setup looks good, then start the experiment loop.

## Runtime Worker And Environment

Use the PJ worker for training and smoke tests:

```bash
ssh -CAXY ws-d22fb142a022623d-worker-22llm.yulang+root.ailab-beam.pod@h.pjlab.org.cn
```

On the worker, activate the existing conda environment before running project commands:

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate esmfold2
cd /mnt/shared-storage-gpfs2/beam-gpfs02/yulang/master/SR_2.0/autoresearch_base
export MPLCONFIGDIR=/tmp/matplotlib
```

The shared storage path is mounted on the worker, so code edits made in this repository are visible there. Do not reinstall dependencies unless the environment is missing a required package.

## Experimentation

Each experiment trains one contact probe on prepared ESMC attention-map features and evaluates it on fixed eval proteins. Launch it from this directory:

```bash
python train.py
```

Smoke runs are useful for checking mechanics:

```bash
python train.py --data-root protein_data/smoke --epochs 2
```

**What you CAN do:**
- Modify `train.py`.
- Change the probe model, optimizer, layer selection, pair sampling, loss, schedules, and training hyperparameters.
- Use any layer that exists in `protein_data/full/features`; check valid choices with `list_available_layers()`.

**What you CANNOT do:**
- Modify `prepare.py`.
- Modify prepared data, labels, or the evaluation metric.
- Treat `auto_records/` artifacts as source code. They are run outputs, not code state.

**Goal:** maximize `primary_metric`, which is currently `eval_long_P@L`. Higher is better.

**Simplicity criterion:** prefer simple, reviewable changes. A tiny metric gain with much more complexity is usually not worth keeping unless the figures show a clear qualitative improvement.

## Outputs And Artifacts

Git tracks the code state. It should answer: **what code produced this run?**

`auto_records/{timestamp}_outputs/` stores the complete run artifacts. It should answer: **what did this run produce?**

Each completed run writes:

```text
auto_records/{timestamp}_outputs/
  train_loss.csv
  eval_metrics.csv
  summary.csv
  summary.json
  predictions/eval/layer_XX/*.npy
  figures/train_loss.png
  figures/eval_long_p_at_l.png
  figures/contact_maps_eval_layer_XX.png
```

`results.tsv` is the index connecting git code versions to full artifacts:

```text
timestamp	commit	primary_metric	layer	output_dir	status	description	peak_vram_mb	train_loss	total_seconds	num_params
```

Important fields:

- `commit`: short git commit for the code that produced the run. If the directory is not inside a git repo, this is `unknown`.
- `primary_metric`: the aggregate eval `eval_long_P@L`.
- `output_dir`: path to the complete artifact directory, including figures and predictions.
- `status`: initially `pending`; after review, update to `keep`, `discard`, or `crash`.
- `description`: short text describing the experiment idea.

Do not commit `results.tsv` or `auto_records/` unless the human explicitly asks for archival. They are experiment records, not source changes.

## The Git Relationship

Git is used to preserve and compare code variants, not to store full experiment results.

Keep commits local only. Do not push, open pull requests, or otherwise submit changes to GitHub unless the human explicitly asks.

The intended relationship is:

```text
git commit
  code version for one experiment

auto_records/{timestamp}_outputs/
  metrics, figures, predictions, and summary for that experiment

results.tsv
  tabular index linking commit -> primary_metric -> output_dir
```

The branch advances only when the code change is worth keeping. Bad experiments can still keep their artifact directory for inspection, but their code should be discarded by returning to the previous good commit. The previous good commit is the latest row in `results.tsv` whose `status` is `keep`.

## Experiment Loop

LOOP:

1. Inspect current git state and current best row in `results.tsv`.
2. Modify `train.py` with one clear experimental idea.
3. Commit the code change before running:

```bash
git add train.py
git commit -m "brief experiment description"
```

4. Run the experiment and capture terminal logs if desired:

```bash
python train.py --description "brief experiment description" > run.log 2>&1
```

5. Inspect the terminal summary, `summary.json`, and the figures under the printed `output_dir`.
6. Review the appended `results.tsv` row. Change `status` from `pending` to:
   - `keep` if `primary_metric` improves or the qualitative figures justify the change.
   - `discard` if the run is worse or not worth the added complexity.
   - `crash` if the run failed before producing valid metrics.
7. If keeping, continue from the new commit.
8. If discarding, find the latest `keep` row in `results.tsv`, reset the code to that commit, and keep the discarded run's `auto_records` output directory as evidence unless the user asks to clean it.

Crashes should be debugged if the issue is a simple implementation bug. If the idea itself is broken, record the failed attempt and move on.

Once the loop begins, keep iterating until the human interrupts or changes the goal.
