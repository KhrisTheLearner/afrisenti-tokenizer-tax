# CLOUDSETUP.md: running the study on Nautilus

This guide shows how to rerun the study on the [National Research Platform (Nautilus)](https://nrp.ai/documentation/) as Kubernetes Jobs: the data step, the twelve-language grid (TF-IDF, LaBSE, AfroXLMR and the XLM-R base extension, 96 runs) and the analysis. I ran every step below this way in December 2026, and the times and sizes here are the ones I measured; the logs are in [`evidence/`](evidence/). To run the code on your own machine instead, see [`SETUP.md`](SETUP.md).

## What you need

- A Nautilus account with access to a namespace, `kubectl`, and a kubeconfig from the NRP portal. The manifests use the class namespace `gp-engine-mizzou-dsa-cloud`.
- A PersistentVolumeClaim that several pods can mount at once (`ReadWriteMany`). The manifests use `cmmnh-pv` (50Gi, `rook-cephfs`). About 30Gi is enough: the Hugging Face cache, the generated data, the results, and the kept Kinyarwanda and Swahili models.
- Nothing to build. The images are public in this project's registry on NRP GitLab, `gitlab-registry.nrp-nautilus.io/cmmnh/afrisenti-tokenizer-tax`, and every manifest pins the tag of the commit it was built from (see [Images](#images)).

If you work in another namespace or with another claim, change the names before applying anything. From the repository folder:

```bash
sed -i -e 's/gp-engine-mizzou-dsa-cloud/<your-namespace>/' -e 's/cmmnh-pv/<your-claim>/' -e 's/-cmmnh/-<your-suffix>/' k8s/*.yml
```

The commands in this guide use my namespace, my claim and my pawprint (`cmmnh`); change them the same way.

A claim, if you need one:

```yaml
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: <your-claim>
spec:
  storageClassName: rook-cephfs
  accessModes: [ReadWriteMany]
  resources:
    requests:
      storage: 30Gi
```

## How the pieces fit

- **The image** holds the code, the small reference files in `data/`, October's reference results in `results/` (rows and predicted classes only, no tweet text) and every package, pinned in `requirements.txt`. It never holds a tweet.
- **The claim** is mounted at `/data`, a path that is empty in the image, so nothing in the image is hidden. Everything produced or downloaded goes there: the generated data and all outputs under `/data/tokenizer-tax-work` (the scripts read the variable `TOKTAX_WORK_DIR`), the Hugging Face cache under `/data/hf_cache` (`HF_HOME`).
- **Every Job checks itself and fails loudly.** The data step stops if any of 456 October counts differs, the grid stops if Kinyarwanda does not reproduce the preliminary study, and the analysis stops if its code does not reproduce October's own tables. A failure is exit code 1, and the GPU Jobs' `podFailurePolicy` ends the Job at once on exit code 1 instead of retrying it. A pod that the cluster takes away (an eviction, a failed node) is retried up to twice, and the grid script skips every run that already has its results, so a retry resumes where the last pod stopped.
- **The GPU Jobs ask for an Ampere or newer card with 16 to 48 GB** (node affinity on `nvidia.com/gpu.product`). The image's torch is the CUDA 13 build, which needs driver 580 or newer and compute capability 7.5 or higher; every NRP GPU node had driver 580, 595 or 615 in December 2026. A100, H100 and H200 cards are left out on purpose: base-size models do not need them.

## The steps, in order

Run each step from the repository folder, wait until its pod shows `Completed`, read the check in its log, save the log if you want it as evidence, then delete the Job. Save your logs and outputs in a new folder such as `rerun/`, so my December 2026 evidence stays as it is. Deleting a Job never deletes what it wrote to the claim.

| Step | Manifest | Image | Requests | Took (Dec 2026) |
|---|---|---|---|---|
| 0. GPU check (optional) | `k8s/pod_gpu_check.yml` | `:88de0b4a` | 1 GPU, 1 CPU, 4Gi | 4 s after a 2 min image pull |
| 1. Data | `k8s/job_prepare_data.yml` | `:d2594729` | 1 CPU, 1Gi | 17 s after a 2 min image pull |
| 2. Models | `k8s/job_prefetch_models.yml` | `:1047a1f5` | 1 CPU, 6Gi | 80 s after the pull |
| 3. Kinyarwanda test | `k8s/job_grid_kin.yml` | `:1047a1f5` | 1 GPU, 4 CPU, 16Gi | 12.5 min |
| 4. TF-IDF, 11 languages | `k8s/job_grid_tfidf.yml` | `:5a333086` | 2 CPU, 4Gi | under 1 min of fitting |
| 5. GPU batches A to E | `k8s/job_grid_a.yml` … `_e.yml` | `:5a333086` | 1 GPU, 2 CPU, 10Gi | 20 to 46 min each |
| 6. Analysis | `k8s/job_analyze.yml` | `:8a2488e4` | 1 CPU, 2Gi | about 40 s after the pull |
| 7. Copy the outputs | `k8s/pod_copy_results.yml` | `python:3.12.9-slim` | 0.1 CPU, 128Mi | a few seconds |

The commands for one step, with the data step as the example (the other steps change only the file and the Job name):

```bash
mkdir -p rerun
kubectl apply --dry-run=server -f k8s/job_prepare_data.yml && kubectl apply -f k8s/job_prepare_data.yml
kubectl get pods -l job-name=prepare-data-cmmnh -o wide -w      # Ctrl+C once it shows Completed or Error
kubectl logs job/prepare-data-cmmnh > rerun/prepare_data_job.log
kubectl delete job prepare-data-cmmnh
```

### 1. Data

`scripts/prepare_data.py` downloads AfriSenti from the Hugging Face Hub at the parquet commit recorded in `data/afrisenti_audit.csv`, normalizes the tweets, removes training rows that copy a validation or test tweet, and retypes the Kinyarwanda test set. It writes `data/afrisenti_normalized.parquet` and `data/kin_test_retyped.csv` under `/data/tokenizer-tax-work`.

Check: the log ends with all 456 audit counts matched and these two hashes, the same on three runs at three sites: SDSC and UNL in November from a git clone, Calit2 in December from the image:

```
saved data/afrisenti_normalized.parquet: 106828 rows, sha256 e6e8b347b2c54726f460dc711a590c971a938dea92847416cffe89953063ce5e
saved data/kin_test_retyped.csv: 1026 rows, sha256 9ff95d4d40bd7ae8367d46bc74f092b8fcabf9dd599410c5152fc0befdd5d132
```

### 2. Models

Downloads AfroXLMR-base and LaBSE at the commits October measured (read from `data/afrisenti_fertility.csv`) and XLM-R base at the Hub's current commit, writes the three pins to `results/model_pins.json`, then reloads all three with the network off. GPU Jobs then run offline (`HF_HUB_OFFLINE=1`), so no GPU time goes to downloads and only the pinned files can load.

Check: three `offline load OK` lines and `PREFETCH DONE`. The December 2026 pins are AfroXLMR `25f27299c247a6b73a767bd82d12444138b19337`, LaBSE `836121a0533e5664b21c7aacc5d22951f2b8b25b` and XLM-R base `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`. If you pin a newer XLM-R commit, put it in `XLMR_COMMIT` in the grid manifests: `run_grid.py` refuses to run XLM-R without a pin.

### 3. The Kinyarwanda test

All four pipelines on Kinyarwanda, seeds 42, 43 and 44. It reproduces the preliminary study before anything else runs, and its times sized the batches.

Check: three `kin check … PASS` lines. The targets are the preliminary study's test accuracy and macro F1 (`EXPECTED_KIN` in `run_grid.py`): TF-IDF 0.5965 and 0.6006, exact; LaBSE 0.6433 and 0.6484, within 0.005; AfroXLMR, the mean of the three seeds, 0.659 and 0.662, within 0.015. If a line says FAIL, the Job fails with exit code 1 and the other languages should not run.

### 4 and 5. The grid

TF-IDF never needs a GPU, so it runs for the other eleven languages in one CPU Job. The GPU work runs in five batches balanced by training size, each one language after another on one GPU, LaBSE and AfroXLMR before XLM-R:

| Batch | Languages | Training tweets |
|---|---|---|
| A | hau | 13,957 |
| B | ibo, tso | 10,958 |
| C | yor, arq, swa | 11,740 |
| D | amh, ary | 11,565 |
| E | pcm, twi, por | 10,117 |

Run at most two batches at a time (A and B, then C and D, then E), as my instructor advised for a shared cluster. Five batches rather than one Job per language, because every Job pays a fixed cost before any training: 2 to 4 minutes to pull the 3.25 GB image on a new node. Loading LaBSE from the network volume could also take up to 4.5 minutes for each language.

Check: each batch's log ends with `done; peak host memory … MiB, threads torch 2, OMP_NUM_THREADS 2`. In my runs the peaks were 3.3 to 4.5 GiB of the 10Gi requested.

### 6. Analysis

`scripts/analyze_grid.py` first recomputes October's results table and correlations from October's own files and stops unless they match `results/table_results.csv` and `results/correlations.csv`; then it merges the 96 runs, audits their provenance, compares every prediction with October's, redoes the Spearman tests (also for XLM-R base, after checking that it shares AfroXLMR's tokenizer), and writes tables, `summary.json` and two figures to `/data/tokenizer-tax-work/results/analysis`.

Check: the log starts with `port check: … match` and ends with `ANALYSIS DONE`.

### 7. Copy the outputs

`kubectl cp` needs a running container, and a finished Job has none, so a small Pod mounts the claim (read only) while you copy:

```bash
kubectl apply -f k8s/pod_copy_results.yml && kubectl wait --for=condition=Ready pod/copy-results-cmmnh --timeout=10m
kubectl cp copy-results-cmmnh:/data/tokenizer-tax-work/results/analysis rerun/analysis
kubectl cp copy-results-cmmnh:/data/tokenizer-tax-work/results/grid rerun/grid
kubectl cp copy-results-cmmnh:/data/tokenizer-tax-work/results/predictions rerun/predictions
kubectl delete pod copy-results-cmmnh
```

### Clean up

When you finish, only your claim should be left:

```bash
kubectl get jobs,pods -n gp-engine-mizzou-dsa-cloud | grep -i cmmnh      # prints nothing when clean
```

## Images

Each manifest pins the image built from the commit that was current when that step was written; the pipeline in `.gitlab-ci.yml` builds every push to `main` with Kaniko and tags the image with the commit's short SHA, and the image records the full commit in the variable `CODE_COMMIT`, which the scripts write into their outputs. All the tags below stay in the registry:

| Tag | What it added | Used by |
|---|---|---|
| `88de0b4a` | the training packages (torch 2.12.1 CUDA 13 build, transformers 4.57.6, sentence-transformers 5.6.0) | the GPU check |
| `d2594729` | outputs written to `TOKTAX_WORK_DIR`, the commit recorded in the image | the data step |
| `1047a1f5` | the grid script for Nautilus: one results file per language and pipeline, the XLM-R pipeline, bf16 only where the GPU supports it | the model step and the Kinyarwanda test |
| `5a333086` | peak host memory on every results row | the TF-IDF Job and the GPU batches |
| `8a2488e4` | the analysis script, matplotlib, October's reference results | the analysis |

To build your own: push this repository to a project on NRP GitLab (public, so nodes can pull without a key), let the pipeline run, and put your tag in the manifests. A change to the code rebuilds in about 2.5 to 9 minutes, because the 3 GB package layer comes from Kaniko's cache.

## When something goes wrong

- **The pod stays `Pending`.** Read the reason: `kubectl describe pod -l job-name=<job> | tail -n 8`. `Insufficient nvidia.com/gpu` means every listed GPU is busy: wait, it starts on its own. `Insufficient cpu` or `Insufficient memory` means the request is larger than what free GPU nodes have. My batches first asked for 4 CPU and 16Gi and waited 16 minutes; with 2 CPU and 10Gi, batch A got a node within seconds.
- **`ImagePullBackOff` or `ErrImagePull`.** The tag does not exist yet: the pipeline for that commit has not finished, or failed.
- **`Error` with exit code 1.** One of the checks failed. Read the end of the log first: it says which check and why.
- **Exit code 137.** Out of memory: raise the memory request and limit (keep the limit within 20 percent of the request, as NRP requires).
- **CPU work much slower than expected.** Without a limit, numpy and torch start one thread per core of the node, far more than the pod's CPUs. The manifests set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to the pod's CPU count; without them, the Kinyarwanda TF-IDF fit took 80 s, and with them the other eleven languages took 31 s together.
- **A long paste looks cut off in the terminal.** The terminal may draw only part of it. Check the file you wrote instead of the screen: `wc -l` and `md5sum`.

## NRP rules these manifests follow

Limits within 20 percent of requests; resource use within NRP's targets (in December 2026 the GPU batches used 33 to 45 percent of their memory request, the TF-IDF Job 26 percent); no Job ends with `sleep` (only the copy Pod waits, for at most 30 minutes, and is deleted right after the copy); finished Jobs and Pods deleted once their logs are saved.
