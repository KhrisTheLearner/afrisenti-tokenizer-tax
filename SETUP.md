# SETUP.md: running the study on your own machine

This guide shows how to rerun the study's data step, its 96 runs and its main tests on one machine, with the same three scripts that my Kubernetes Jobs ran on Nautilus in December 2026 (see [`CLOUDSETUP.md`](CLOUDSETUP.md)):

1. `scripts/prepare_data.py` rebuilds the data and checks it against October's counts;
2. `scripts/run_grid.py` runs the pipelines on the twelve languages;
3. `scripts/analyze_grid.py` compares the rerun with October's results.

The notebooks hold the printed outputs of my October 2026 runs. They are the record of how the paper's results were made, not the way to rerun them: notebook 02 reads October's `results/grid.csv` and would not see a rerun. To run the notebooks exactly as I did in October, use release v1.0.0 (`git checkout v1.0.0`), whose README gives the steps.

## What you need

- **Linux or macOS**, with Python 3.12 (I used 3.12.9) and git. The scripts read their peak memory with Python's `resource` module, which does not exist on Windows; on Windows, use WSL.
- **An internet connection** for the first run. The data and the three models come from the Hugging Face Hub, and they are public, so you need no account or token.
- **Disk:** a few GB for the quick check (mostly the packages); about 20 GB for the full rerun. The kept Kinyarwanda and Swahili models alone take about 7 GB.
- **For the full rerun, an NVIDIA GPU** with 8 GB of memory or more (the fine-tunes peaked at 4.9 GiB), driver 580 or newer and compute capability 7.5 or higher. On Linux, `pip` installs torch 2.12.1 as a CUDA 13 build, which needs that driver. My GPUs were an RTX 4000 Ada in October and A10 and RTX 3090 cards in December, all running bfloat16. An older GPU runs in float16, and the scripts record which one each run used.
- **Without a GPU,** the data step, TF-IDF and the analysis still run, on the CPU. LaBSE also works on a CPU but slowly, and the 72 fine-tunes are not practical there.

## Install

```bash
git clone https://github.com/KhrisTheLearner/afrisenti-tokenizer-tax.git
cd afrisenti-tokenizer-tax
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On a GPU machine, check that torch sees the GPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

It should print `2.12.1` and `True`.

## Two settings

```bash
export TOKTAX_WORK_DIR=~/toktax-work
export XLMR_COMMIT=e73636d4f797dec63c3081bb6ed5c7b0bb3f2089
```

- `TOKTAX_WORK_DIR` is the folder for everything the scripts produce: the data, the results, the models. It must be outside the repository: `results/` holds my October results under the same file names, so the scripts refuse to start if the variable is missing or names the repository folder. The scripts create the folder if it does not exist.
- `XLMR_COMMIT` is the XLM-R base revision I pinned in December 2026. AfroXLMR and LaBSE need no setting: the grid loads them at the commits recorded in `data/afrisenti_fertility.csv`.
- Both settings last until you close the terminal. In a new terminal, activate the environment and set them again.
- You do not need to set `CODE_COMMIT`: every results row records the commit of the code, read from the `.git` folder.

## Quick check, on a CPU, in a few minutes

This check needs no GPU. It shows that the data and the simplest pipeline give exactly my numbers.

```bash
python scripts/prepare_data.py
python scripts/run_grid.py kin --pipelines tfidf
```

1. The data step downloads AfriSenti at the pinned commit, checks it against October's audit, and prints these lines near the end (each line starts with the time). The two hashes are the ones my three runs at three Nautilus sites produced:

   ```
   all 456 counts match the October audit (12 languages x 38 measures)
   saved data/afrisenti_normalized.parquet: 106828 rows, sha256 e6e8b347b2c54726f460dc711a590c971a938dea92847416cffe89953063ce5e
   saved data/kin_test_retyped.csv: 1026 rows, sha256 9ff95d4d40bd7ae8367d46bc74f092b8fcabf9dd599410c5152fc0befdd5d132
   ```

2. TF-IDF on Kinyarwanda should print:

   ```
   kin check tfidf: accuracy 0.5965 against e501 0.5965, macro F1 0.6006 against 0.6006: PASS
   ```

   The two lines after it say `not enough rows yet` for LaBSE and AfroXLMR, which is expected: only TF-IDF ran. TF-IDF gave identical results on every machine I used.

## The full rerun, on a GPU

### 1. Record the model pins

The analysis checks every run against this file. On Nautilus, a Job wrote it while downloading the models (step 2 of `CLOUDSETUP.md`); here you write it yourself, with the same three commits:

```bash
mkdir -p "$TOKTAX_WORK_DIR/results"
cat > "$TOKTAX_WORK_DIR/results/model_pins.json" <<'EOF'
{
  "Davlan/afro-xlmr-base": "25f27299c247a6b73a767bd82d12444138b19337",
  "sentence-transformers/LaBSE": "836121a0533e5664b21c7aacc5d22951f2b8b25b",
  "FacebookAI/xlm-roberta-base": "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
}
EOF
```

### 2. Run the grid

```bash
nohup python scripts/run_grid.py kin swa tso arq por twi pcm ary amh yor ibo hau --pipelines tfidf labse afroxlmr xlmr > "$TOKTAX_WORK_DIR/grid.log" 2>&1 &
tail -f "$TOKTAX_WORK_DIR/grid.log"      # Ctrl+C stops the display, not the run
```

- This is 96 runs: TF-IDF and LaBSE once per language, AfroXLMR and XLM-R base with seeds 42, 43 and 44.
- Kinyarwanda runs first. After its runs, three `kin check … PASS` lines must appear; if one says FAIL, the script stops with exit code 1 and the other languages do not run. The targets and tolerances are in step 3 of `CLOUDSETUP.md`.
- On Nautilus, the Kinyarwanda test and the five batches added up to about 2 hours 40 minutes on one GPU at a time. Expect about that on a similar GPU.
- If the run stops (a power cut, a closed laptop), start the same command again: every finished run is skipped.
- The last line is `done; peak host memory … MiB`.

### 3. Run the analysis

```bash
python scripts/analyze_grid.py
```

- The log starts with `port check: … match`: before it touches your results, the script recomputes my October table and correlations from October's own files and stops if its code does not reproduce them.
- It ends with `ANALYSIS DONE`. The tables, `summary.json` and two figures are in `$TOKTAX_WORK_DIR/results/analysis/`.
- Compare them with mine in [`evidence/analysis/`](evidence/analysis/). TF-IDF should be identical. LaBSE and the fine-tunes come out close but not always identical on a different GPU: in my December rerun, LaBSE was identical to October in 9 of 12 languages, with 99.8 percent of test predictions the same, and every AfroXLMR language stayed within 1.6 of October's seed standard deviations, with 88.5 percent of predictions the same.
- On a GPU without bfloat16, the provenance line says `gpu_pipelines_on_cuda_bf16 FAILED`. That line records how the runs were made; it does not stop the analysis.

## When something goes wrong

- **`TOKTAX_WORK_DIR is not set, or it is the repository folder`.** Set it as in "Two settings". A new terminal forgets it.
- **`FileNotFoundError` for `afrisenti_normalized.parquet`.** The data step has not run, or it wrote to another folder. All three scripts must see the same `TOKTAX_WORK_DIR`.
- **`XLMR_COMMIT is not set`.** Set it as in "Two settings". Only the XLM-R pipeline needs it.
- **`kin does not reproduce e501`.** Read the three `kin check` lines above it. Then compare `pip list` with `requirements.txt`: a different package version is the first thing to rule out.
- **`torch.cuda.is_available()` prints `False` on a GPU machine.** Run `nvidia-smi`: the driver must be 580 or newer.
- **`CUDA out of memory`.** The GPU is too small for the fine-tunes; they need about 5 GiB.
- **`expected 96 runs, found …` in the analysis.** The grid has not finished. Start the grid command again; it skips what is done.
- **`No module named 'resource'`.** This is native Windows. Use WSL.
