# scripts/analyze_grid.py: the analysis of the Nautilus grid, run as a CPU Job after the GPU batches (k8s/job_analyze.yml).
# It ports notebook Cells 2.2 (results table, gains with paired bootstrap intervals, compute table) and 2.3 (Spearman tests and the
# main figure) without changing their methods, and adds what the cloud reproduction needs:
#   1. merge the per-language result files, check that all 96 runs are there, recount every score from the saved predictions,
#      and audit the provenance written on every row (image commit, model pins, precision, device, node);
#   2. the reproduction against October: same tweets, same seed, so the share of test tweets with the same predicted label,
#      and each language's difference next to October's own seed spread;
#   3. Cell 2.3's tests on the Nautilus results, and the same questions for XLM-R base, which shares AfroXLMR's tokenizer;
#   4. XLM-R base against AfroXLMR, with the paired bootstrap of Cell 2.2, and the runs that predicted a single class;
#   5. the compute and resource tables, per pipeline and per node, next to October's compute table.
# Before using the Nautilus results, the script recomputes October's table and correlations from October's own files with the
# ported code and stops if they differ from results/table_results.csv and results/correlations.csv: the port is checked, not assumed.
# Inputs: October's results/ in the repository or the image (read only); the rerun's outputs under TOKTAX_WORK_DIR, which must be another folder.
# Outputs: TOKTAX_WORK_DIR/results/analysis/ (CSV tables, summary.json, two figures as PDF and PNG). CPU only; no tweet is printed.
# Usage, from the repository folder: python scripts/analyze_grid.py
import json, os, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import accuracy_score, f1_score
import matplotlib
matplotlib.use("Agg") # no screen in a pod
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] # the repository folder: code, reference files and October's results, read only
WORK = Path(os.environ.get("TOKTAX_WORK_DIR", ROOT)).expanduser().resolve() # the rerun's data and outputs
if WORK == ROOT: # the analysis compares the rerun with October's files, so the two must be in different folders
    sys.exit("TOKTAX_WORK_DIR is not set, or it is the repository folder: set it to the folder the grid wrote to (see SETUP.md)")
AUDIT_PATH = ROOT / "data" / "afrisenti_audit.csv" # the split sizes and the parquet commit
FERT_PATH = ROOT / "data" / "afrisenti_fertility.csv" # tokens per word and the tokenizer commits, Cell 1.3
COV_PATH = ROOT / "data" / "coverage.csv" # the pretraining coverage classes, Cell 1.4
OCT_GRID = ROOT / "results" / "grid.csv" # October's 120 rows
OCT_PRED = ROOT / "results" / "predictions" # October's prediction files
OCT_TABLE = ROOT / "results" / "table_results.csv" # October's Cell 2.2 output, to check the port
OCT_CORR = ROOT / "results" / "correlations.csv" # October's Cell 2.3 output, to check the port
NAU_GRID = WORK / "results" / "grid" # one file per language and pipeline, written by run_grid.py
NAU_PRED = WORK / "results" / "predictions"
NORM_PATH = WORK / "data" / "afrisenti_normalized.parquet" # the test labels, from prepare_data.py
PINS_PATH = WORK / "results" / "model_pins.json" # written by the prefetch Job
OUT = WORK / "results" / "analysis"

LANGS = ["kin", "swa", "tso", "arq", "por", "twi", "pcm", "ary", "amh", "yor", "ibo", "hau"] # the order of the audit
SEEDS = {"tfidf": [42], "labse": [42], "afroxlmr": [42, 43, 44], "xlmr": [42, 43, 44]}
OCT_PIPES = ["tfidf", "labse", "afroxlmr"] # October had no XLM-R
FINETUNES = ["afroxlmr", "xlmr"]
N_BOOT, BOOT_SEED = 1000, 42 # Cell 2.2
N_PERM, N_BOOT_CORR, SEED = 10000, 10000, 42 # Cell 2.3

def log(msg):
    print(msg, flush=True)

# ---------- Cell 2.2's functions, unchanged ----------
def macro_f1_rows(codes):
    codes = np.asarray(codes) # (..., n) integers, label * 3 + prediction for each tweet; one macro F1 per row comes back
    counts = np.stack([(codes == c).sum(axis=-1) for c in range(9)], axis=-1) # the 3 x 3 confusion matrix of each row, flattened
    tp = counts[..., [0, 4, 8]]
    true = counts.reshape(*counts.shape[:-1], 3, 3).sum(axis=-1)
    pred = counts.reshape(*counts.shape[:-1], 3, 3).sum(axis=-2)
    denom = true + pred
    f1 = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), np.nan) # a class absent from both label and prediction is left out, as sklearn does
    return np.nanmean(f1, axis=-1)

def interval(b):
    return np.percentile(b, 2.5), np.percentile(b, 97.5)

# ---------- Cell 2.3's functions, unchanged ----------
def spearman_rows(X, Y):
    rx, ry = rankdata(X, axis=-1), rankdata(Y, axis=-1)
    rx = rx - rx.mean(axis=-1, keepdims=True); ry = ry - ry.mean(axis=-1, keepdims=True)
    return (rx * ry).sum(axis=-1) / np.sqrt((rx ** 2).sum(axis=-1) * (ry ** 2).sum(axis=-1))

def partial_rows(X, Y, Z):
    rxy, rxz, ryz = spearman_rows(X, Y), spearman_rows(X, Z), spearman_rows(Y, Z)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))

audit = pd.read_csv(AUDIT_PATH).set_index("lang")
fert = pd.read_csv(FERT_PATH)
cov = pd.read_csv(COV_PATH)
labels = pd.read_parquet(NORM_PATH, columns=["lang", "split", "label"]).query("split == 'test'")
OUT.mkdir(parents=True, exist_ok=True)

def save(df, name):
    path = OUT / name; tmp = path.with_name(path.name + ".partial")
    df.to_csv(tmp, index=False); os.replace(tmp, path)
    log(f"saved results/analysis/{name}: {df.shape[0]} rows, {df.shape[1]} columns")

def results_table(grid, pred_dir, pipes):
    """Cell 2.2 for any set of pipelines: checks the rows, recounts every score from the predictions, and builds the per-language
    table with paired bootstrap intervals. Returns the run table, the language table, and the coded predictions."""
    seeds = {p: SEEDS[p] for p in pipes}
    runs = [(lang, p, s) for lang in LANGS for p, ss in seeds.items() for s in ss]
    missing = [r for r in runs for split in ["validation", "test"] if not ((grid["lang"] == r[0]) & (grid["pipeline"] == r[1]) & (grid["seed"] == r[2]) & (grid["split"] == split)).any()]
    assert not missing, f"the grid is not complete, these runs have no row yet: {sorted(set(missing))}"
    dup = grid.duplicated(["lang", "pipeline", "seed", "split"]).sum()
    assert dup == 0, f"{dup} runs have two rows in the grid"
    test = grid[grid["split"] == "test"].set_index(["lang", "pipeline", "seed"])
    val = grid[grid["split"] == "validation"].set_index(["lang", "pipeline", "seed"])
    rows, codes, preds = [], {}, {}
    for lang, p, s in runs:
        f = pd.read_csv(pred_dir / f"{lang}_{p}_seed{s}.csv")
        y_true = labels.loc[labels["lang"] == lang, "label"].to_numpy()
        assert len(f) == audit.loc[lang, "test"] and (f["label"].to_numpy() == y_true).all(), f"{lang} {p} seed {s}: the prediction file does not match the test split"
        c = f["label"].to_numpy() * 3 + f["pred"].to_numpy()
        acc, f1 = accuracy_score(f["label"], f["pred"]), f1_score(f["label"], f["pred"], average="macro")
        t, v = test.loc[(lang, p, s)], val.loc[(lang, p, s)]
        assert abs(acc - t["accuracy"]) < 1e-9 and abs(f1 - t["macro_f1"]) < 1e-9 and abs(macro_f1_rows(c) - f1) < 1e-12, f"{lang} {p} seed {s}: the grid row and the predictions disagree"
        codes.setdefault((lang, p), []).append(c)
        preds[(lang, p, s)] = f["pred"].to_numpy()
        rows.append({"lang": lang, "pipeline": p, "seed": s, "val_accuracy": v["accuracy"], "val_macro_f1": v["macro_f1"], "test_accuracy": acc, "test_macro_f1": f1,
                     "best_epoch": t.get("best_epoch"), "train_time_s": t.get("train_time_s"), "peak_gpu_gib": t.get("peak_gpu_gib"), "n_features": t.get("n_features"), "device": t.get("device"),
                     "n_pred_classes": int(f["pred"].nunique())})
    run_table = pd.DataFrame(rows)
    out = []
    for lang in LANGS:
        n = int(audit.loc[lang, "test"])
        idx = np.random.default_rng(BOOT_SEED).integers(0, n, size=(N_BOOT, n)) # the same resamples for every pipeline of this language: paired
        point, boot = {}, {}
        for p in seeds:
            c = np.array(codes[(lang, p)])
            point[p] = macro_f1_rows(c)
            boot[p] = macro_f1_rows(c[:, idx]).mean(axis=0)
        acc = {p: np.array([test.loc[(lang, p, s), "accuracy"] for s in seeds[p]]) for p in seeds}
        row = {"lang": lang, "n_test": n, "train_final": int(audit.loc[lang, "train_final"]), "n_boot": N_BOOT, "boot_seed": BOOT_SEED}
        for p in seeds:
            lo, hi = interval(boot[p])
            row |= {f"{p}_accuracy": acc[p].mean(), f"{p}_macro_f1": point[p].mean(), f"{p}_macro_f1_lo": lo, f"{p}_macro_f1_hi": hi}
        for p in [q for q in FINETUNES if q in seeds]:
            row |= {f"{p}_accuracy_sd": acc[p].std(ddof=1), f"{p}_macro_f1_sd": point[p].std(ddof=1), f"{p}_macro_f1_seeds": "/".join(f"{v:.4f}" for v in point[p])}
        pairs = [("gain_labse", "labse", "tfidf"), ("gain_afroxlmr", "afroxlmr", "tfidf"), ("gain_step2", "afroxlmr", "labse")]
        if "xlmr" in seeds:
            pairs += [("gain_xlmr", "xlmr", "tfidf"), ("xlmr_vs_afroxlmr", "xlmr", "afroxlmr")] # the extension: XLM-R over TF-IDF, and XLM-R against AfroXLMR on the same resamples
        for name, a, b in pairs:
            lo, hi = interval(boot[a] - boot[b])
            row |= {name: point[a].mean() - point[b].mean(), f"{name}_lo": lo, f"{name}_hi": hi}
        out.append(row)
    return run_table, pd.DataFrame(out), preds

TESTS = [("primary", "afroxlmr_tpw", "gain_afroxlmr"), ("exploratory", "labse_tpw", "gain_labse"),
         ("exploratory", "oov_rate", "gain_afroxlmr"), ("exploratory", "oov_rate", "gain_labse"),
         ("exploratory", "log_train", "gain_afroxlmr"), ("exploratory", "log_train", "gain_labse"),
         ("exploratory", "afroxlmr_tpw", "gain_step2"),
         ("exploratory", "afroxlmr_tpw", "labse_tpw"), ("exploratory", "afroxlmr_tpw", "oov_rate")] # Cell 2.3's list, in its order
PARTIALS = [("afroxlmr_tpw", "gain_afroxlmr", "log_train"), ("labse_tpw", "gain_labse", "log_train")]
DEFINITIONS = ["tweettok", "pattern", "content"]
EXTENSION = [("extension", "afroxlmr_tpw", "gain_xlmr"), # the primary question for XLM-R base: same tokenizer, so the same tokens per word
             ("extension", "log_train", "gain_xlmr"),
             ("extension", "afroxlmr_tpw", "xlmr_vs_afroxlmr"), ("extension", "log_train", "xlmr_vs_afroxlmr")]

def correlations(table, extension):
    """Cell 2.3's tests (and, for the Nautilus table, the XLM-R ones) on one results table."""
    d = table.merge(fert.drop(columns=["train_final", "test"]), on="lang").merge(cov[["lang", "afroxlmr_class", "labse_class"]], on="lang").set_index("lang").loc[LANGS]
    assert len(d) == 12, "the files do not cover the same twelve languages"
    d["log_train"] = np.log(d["train_final"])
    n = len(d)
    def correlate(kind, xname, yname, rng):
        x, y = d[xname].to_numpy(float), d[yname].to_numpy(float)
        rho = spearman_rows(x, y)
        assert abs(rho - spearmanr(x, y)[0]) < 1e-12, "the row function disagrees with scipy"
        perm = spearman_rows(x, rng.permuted(np.tile(y, (N_PERM, 1)), axis=1))
        p = ((np.abs(perm) >= abs(rho) - 1e-12).sum() + 1) / (N_PERM + 1)
        idx = rng.integers(0, n, size=(N_BOOT_CORR, n))
        boot = spearman_rows(x[idx], y[idx])
        assert not np.isnan(boot).any(), "a resample had no spread"
        return {"kind": kind, "x": xname, "y": yname, "n": n, "rho": rho, "p_perm": p, "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5), "n_perm": N_PERM, "n_boot": N_BOOT_CORR, "seed": SEED}
    rows = [correlate(kind, xn, yn, np.random.default_rng(SEED)) for kind, xn, yn in TESTS]
    for xn, yn, zn in PARTIALS:
        x, y, z = (d[c].to_numpy(float) for c in (xn, yn, zn))
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, n, size=(N_BOOT_CORR, n))
        boot = partial_rows(x[idx], y[idx], z[idx])
        rows.append({"kind": "partial", "x": xn, "y": yn, "z": zn, "n": n, "rho": partial_rows(x, y, z), "p_perm": np.nan, "ci_lo": np.nanpercentile(boot, 2.5), "ci_hi": np.nanpercentile(boot, 97.5),
                     "n_perm": 0, "n_boot": int(np.isfinite(boot).sum()), "seed": SEED})
    for model in ["afroxlmr", "labse"]:
        for defn in DEFINITIONS:
            rows.append(correlate("sensitivity_definitions", f"{model}_tpw", f"{model}_tpw_{defn}", np.random.default_rng(SEED)))
            rows.append(correlate("sensitivity_primary", f"{model}_tpw_{defn}", f"gain_{model}", np.random.default_rng(SEED)))
    if extension:
        rows += [correlate(kind, xn, yn, np.random.default_rng(SEED)) for kind, xn, yn in EXTENSION]
    return pd.DataFrame(rows), d

# ---------- 0. the port is checked on October's own files ----------
oct_grid = pd.read_csv(OCT_GRID)
_, oct_table, oct_preds = results_table(oct_grid, OCT_PRED, OCT_PIPES)
ref = pd.read_csv(OCT_TABLE)
num = [c for c in ref.columns if c in oct_table.columns and pd.api.types.is_numeric_dtype(ref[c])]
worst = (oct_table[num] - ref[num]).abs().max().max()
assert list(ref["lang"]) == LANGS and worst < 1e-9, f"the ported Cell 2.2 does not reproduce October's table (largest difference {worst})"
oct_corr, _ = correlations(oct_table, extension=False)
ref_corr = pd.read_csv(OCT_CORR)
worst_corr = (oct_corr[["rho", "p_perm", "ci_lo", "ci_hi"]] - ref_corr[["rho", "p_perm", "ci_lo", "ci_hi"]]).abs().max().max()
assert len(oct_corr) == len(ref_corr) and worst_corr < 1e-9, f"the ported Cell 2.3 does not reproduce October's correlations (largest difference {worst_corr})"
log(f"port check: Cells 2.2 and 2.3 recomputed from October's files match results/table_results.csv and results/correlations.csv (largest differences {worst:.1e} and {worst_corr:.1e})")

# ---------- 1. merge, completeness, recount, provenance ----------
files = sorted(NAU_GRID.glob("*.csv"))
nau_grid = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
log(f"merged {len(files)} result files from results/grid/: {len(nau_grid)} rows")
nau_runs, nau_table, nau_preds = results_table(nau_grid, NAU_PRED, list(SEEDS))
n_runs = len(nau_runs)
assert n_runs == 96, f"expected 96 runs, found {n_runs}"
log(f"all {n_runs} runs have their validation row, test row and prediction file; every test score recounts from the predictions")
save(nau_grid.sort_values(["lang", "pipeline", "seed", "split"]), "grid_nautilus.csv") # the merged rows, every column as run_grid.py wrote it

pins = json.loads(PINS_PATH.read_text())
test_rows = nau_grid[nau_grid["split"] == "test"]
checks = {
    "parquet_commit": (test_rows["parquet_commit"] == audit["parquet_commit"].iloc[0]).all(),
    "afroxlmr_commit": (test_rows["afroxlmr_commit"] == fert["afroxlmr_commit"].iloc[0]).all() and fert["afroxlmr_commit"].iloc[0] == pins["Davlan/afro-xlmr-base"],
    "labse_commit": (test_rows["labse_commit"] == fert["labse_commit"].iloc[0]).all() and fert["labse_commit"].iloc[0] == pins["sentence-transformers/LaBSE"],
    "xlmr_commit": (test_rows.loc[test_rows["pipeline"] == "xlmr", "xlmr_commit"] == pins["FacebookAI/xlm-roberta-base"]).all(),
    "gpu_pipelines_on_cuda_bf16": ((test_rows.loc[test_rows["pipeline"] != "tfidf", "device"] == "cuda") & (test_rows.loc[test_rows["pipeline"] != "tfidf", "precision"] == "bf16")).all(),
    "tfidf_on_cpu": (test_rows.loc[test_rows["pipeline"] == "tfidf", "device"] == "cpu").all(),
}
provenance = {
    "checks": {k: bool(v) for k, v in checks.items()},
    "code_commits": test_rows.groupby("code_commit").size().to_dict(),
    "gpus": test_rows[test_rows["pipeline"] != "tfidf"].groupby("gpu").size().to_dict(),
    "nodes": test_rows.groupby("node").size().to_dict(),
    "versions": {c: sorted(test_rows[c].astype(str).unique()) for c in ["python", "numpy", "pandas", "scikit_learn", "torch", "transformers", "sentence_transformers"]},
    "hau_labse_row": test_rows.loc[(test_rows["lang"] == "hau") & (test_rows["pipeline"] == "labse"), ["node", "code_commit", "recorded_at"]].iloc[0].to_dict(),
}
# Does XLM-R base really use AfroXLMR's tokenizer? Checked on the cached tokenizers at the pinned revisions, not assumed.
try:
    from transformers import AutoTokenizer
    ta = AutoTokenizer.from_pretrained("Davlan/afro-xlmr-base", revision=pins["Davlan/afro-xlmr-base"])
    tx = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base", revision=pins["FacebookAI/xlm-roberta-base"])
    sample = pd.read_parquet(NORM_PATH, columns=["split", "text"]).query("split == 'test'")["text"].head(2000).tolist()
    same_vocab = ta.get_vocab() == tx.get_vocab()
    same_ids = all(ta(t)["input_ids"] == tx(t)["input_ids"] for t in sample)
    provenance["tokenizer_identity"] = {"same_vocab": bool(same_vocab), "vocab_size": len(ta.get_vocab()), "same_ids_on_test_tweets": bool(same_ids), "tweets_checked": len(sample)}
except Exception as e: # outside Nautilus the cache may be missing; the log says so instead of guessing
    provenance["tokenizer_identity"] = {"not_checked": f"{type(e).__name__}: {e}"}
(OUT / "provenance.json").write_text(json.dumps(provenance, indent=2, default=str) + "\n")
log("provenance: " + ", ".join(f"{k} {'OK' if v else 'FAILED'}" for k, v in provenance["checks"].items()))
log(f"provenance: image commits {provenance['code_commits']}; GPUs {provenance['gpus']}; tokenizer identity {provenance['tokenizer_identity']}")
log(f"provenance: the hau LaBSE row was written on {provenance['hau_labse_row']['node']} at {provenance['hau_labse_row']['recorded_at']}")

# ---------- the study's table on Nautilus (Cell 2.2), with XLM-R ----------
save(nau_runs, "table_runs_nautilus.csv")
save(nau_table, "table_results_nautilus.csv")
def fmt(row, name):
    return f"{100 * row[name]:+.1f} [{100 * row[f'{name}_lo']:+.1f}, {100 * row[f'{name}_hi']:+.1f}]"
shown = pd.DataFrame({"lang": nau_table["lang"], "TF-IDF": nau_table["tfidf_macro_f1"].map("{:.4f}".format), "LaBSE": nau_table["labse_macro_f1"].map("{:.4f}".format),
                      "AfroXLMR (sd)": [f"{m:.4f} ({s:.4f})" for m, s in zip(nau_table["afroxlmr_macro_f1"], nau_table["afroxlmr_macro_f1_sd"])],
                      "XLM-R (sd)": [f"{m:.4f} ({s:.4f})" for m, s in zip(nau_table["xlmr_macro_f1"], nau_table["xlmr_macro_f1_sd"])],
                      "AfroXLMR - TF-IDF": [fmt(r, "gain_afroxlmr") for _, r in nau_table.iterrows()],
                      "XLM-R - AfroXLMR": [fmt(r, "xlmr_vs_afroxlmr") for _, r in nau_table.iterrows()]})
log("Nautilus test macro F1, and differences in points with 95 percent paired bootstrap intervals:\n" + shown.to_string(index=False))
for name in ["gain_labse", "gain_afroxlmr", "gain_step2", "gain_xlmr", "xlmr_vs_afroxlmr"]:
    above = int((nau_table[f"{name}_lo"] > 0).sum()); below = int((nau_table[f"{name}_hi"] < 0).sum())
    log(f"{name}: interval above zero in {above} languages, below zero in {below}, covering zero in {12 - above - below}")

# ---------- 2. the reproduction against October ----------
rep = []
for lang in LANGS:
    for p in OCT_PIPES:
        for s in SEEDS[p]:
            a, b = oct_preds[(lang, p, s)], nau_preds[(lang, p, s)]
            o = oct_grid[(oct_grid["lang"] == lang) & (oct_grid["pipeline"] == p) & (oct_grid["seed"] == s) & (oct_grid["split"] == "test")].iloc[0]
            r = nau_runs[(nau_runs["lang"] == lang) & (nau_runs["pipeline"] == p) & (nau_runs["seed"] == s)].iloc[0]
            rep.append({"lang": lang, "pipeline": p, "seed": s, "oct_accuracy": o["accuracy"], "nau_accuracy": r["test_accuracy"], "oct_macro_f1": o["macro_f1"], "nau_macro_f1": r["test_macro_f1"],
                        "diff_macro_f1": r["test_macro_f1"] - o["macro_f1"], "same_prediction_share": float((a == b).mean()), "n_test": len(a)})
rep = pd.DataFrame(rep)
save(rep, "reproduction_runs.csv")
summary_rows = []
for (lang, p), g in rep.groupby(["lang", "pipeline"], sort=False):
    oct_sd = g["oct_macro_f1"].std(ddof=1) if len(g) > 1 else np.nan
    diff = g["nau_macro_f1"].mean() - g["oct_macro_f1"].mean()
    summary_rows.append({"lang": lang, "pipeline": p, "seeds": len(g), "oct_macro_f1": g["oct_macro_f1"].mean(), "nau_macro_f1": g["nau_macro_f1"].mean(), "diff": diff,
                         "oct_seed_sd": oct_sd, "diff_over_oct_sd": diff / oct_sd if oct_sd and np.isfinite(oct_sd) else np.nan,
                         "identical_scores": bool((g["diff_macro_f1"].abs() < 1e-12).all()), "same_prediction_share_mean": g["same_prediction_share"].mean()})
rep_summary = pd.DataFrame(summary_rows)
save(rep_summary, "reproduction_summary.csv")
for p in OCT_PIPES:
    part = rep_summary[rep_summary["pipeline"] == p]; runs_p = rep[rep["pipeline"] == p]
    log(f"reproduction {p}: identical scores in {int(part['identical_scores'].sum())} of 12 languages; same prediction on {100 * runs_p['same_prediction_share'].mean():.1f} percent of test tweets on average "
        f"(lowest {100 * runs_p['same_prediction_share'].min():.1f}); mean difference {part['diff'].mean():+.4f}, mean absolute {part['diff'].abs().mean():.4f}")
fine = rep_summary[rep_summary["pipeline"] == "afroxlmr"]
log("reproduction afroxlmr, difference against October's seed spread: " + ", ".join(f"{r.lang} {r.diff:+.4f} ({r.diff_over_oct_sd:+.1f} sd)" for r in fine.itertuples()))

# ---------- 3. Cell 2.3 on Nautilus, with the XLM-R tests ----------
nau_corr, d = correlations(nau_table, extension=True)
nau_corr["october_rho"] = list(oct_corr["rho"]) + [np.nan] * (len(nau_corr) - len(oct_corr)) # October's value next to each test it had
save(nau_corr, "correlations_nautilus.csv")
log("Spearman tests on the Nautilus results (October's rho in the last column):\n" + nau_corr[["kind", "x", "y", "z", "rho", "p_perm", "ci_lo", "ci_hi", "october_rho"]].to_string(index=False, float_format="{:.3f}".format, na_rep=""))

# ---------- 4. XLM-R against AfroXLMR ----------
one_class = nau_runs[nau_runs["pipeline"].isin(FINETUNES) & (nau_runs["n_pred_classes"] == 1)][["lang", "pipeline", "seed", "test_accuracy", "test_macro_f1"]]
save(one_class, "one_class_runs.csv")
log(f"runs that predicted a single class on the test set: {len(one_class)} ({', '.join(f'{r.lang} {r.pipeline} seed {r.seed}' for r in one_class.itertuples()) or 'none'})")
best3 = nau_runs[nau_runs["pipeline"].isin(FINETUNES)].groupby("pipeline")["best_epoch"].apply(lambda s: int((s == 3).sum()))
log(f"fine-tunes whose best epoch was the last one (3 of 3): {best3.to_dict()} out of 36 each")

# ---------- 5. compute and resources ----------
oct_test = oct_grid[oct_grid["split"] == "test"]
comp = []
for p in SEEDS:
    nau_p = test_rows[test_rows["pipeline"] == p]; oct_p = oct_test[oct_test["pipeline"] == p]
    comp.append({"pipeline": p, "runs": len(nau_p), "nau_train_time_total_s": nau_p["train_time_s"].sum(), "nau_train_time_mean_s": nau_p["train_time_s"].mean(),
                 "oct_train_time_total_s": oct_p["train_time_s"].sum() if len(oct_p) else np.nan, "nau_peak_gpu_gib_max": nau_p["peak_gpu_gib"].max() if "peak_gpu_gib" in nau_p else np.nan,
                 "oct_peak_gpu_gib_max": oct_p["peak_gpu_gib"].max() if len(oct_p) else np.nan, "nau_host_peak_mib_max": nau_p["host_peak_mib"].max() if "host_peak_mib" in nau_p else np.nan})
comp = pd.DataFrame(comp)
save(comp, "compute_pipelines.csv")
log("compute per pipeline (training time in seconds, memory peaks):\n" + comp.to_string(index=False, float_format="{:.1f}".format))
by_node = (test_rows.groupby(["node", "gpu"], dropna=False).agg(runs=("seed", "size"), languages=("lang", lambda s: " ".join(sorted(s.unique()))), train_time_s=("train_time_s", "sum"),
                                                  host_peak_mib=("host_peak_mib", "max"), first=("recorded_at", "min"), last=("recorded_at", "max")).reset_index())
save(by_node, "compute_nodes.csv")
log("runs per node:\n" + by_node.to_string(index=False, float_format="{:.0f}".format))

# ---------- the two figures ----------
matplotlib.rcParams["pdf.fonttype"] = 42
fig, ax = plt.subplots(figsize=(3.5, 3.2))
for p, (marker, fill, label) in {"tfidf": ("o", "white", "TF-IDF"), "labse": ("s", "gray", "LaBSE"), "afroxlmr": ("^", "black", "AfroXLMR (3 seeds)")}.items():
    part = rep[rep["pipeline"] == p]
    ax.scatter(100 * part["oct_macro_f1"], 100 * part["nau_macro_f1"], marker=marker, facecolors=fill, edgecolors="black", s=18, lw=0.6, label=f"{label}, n = {len(part)}")
lo_, hi_ = 100 * rep[["oct_macro_f1", "nau_macro_f1"]].min().min() - 2, 100 * rep[["oct_macro_f1", "nau_macro_f1"]].max().max() + 2
ax.plot([lo_, hi_], [lo_, hi_], color="gray", lw=0.6, ls="--")
ax.set_xlim(lo_, hi_); ax.set_ylim(lo_, hi_); ax.set_aspect("equal")
ax.set_xlabel("October 2026, original run (macro F1)", fontsize=8); ax.set_ylabel("Nautilus, Kubernetes Jobs (macro F1)", fontsize=8)
ax.tick_params(labelsize=7); ax.legend(fontsize=6.5, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "fig_reproduction.pdf"); fig.savefig(OUT / "fig_reproduction.png", dpi=300); plt.close(fig)
log("saved results/analysis/fig_reproduction.pdf and .png")

MARKERS = {"adapted": ("o", "black", "AfroXLMR, in its adaptation"), "xlmr_only": ("s", "white", "AfroXLMR, in XLM-R pretraining only"), "neither": ("^", "white", "AfroXLMR, in neither")} # Cell 2.3's markers
fig, ax = plt.subplots(figsize=(3.5, 3.1))
for cls, (marker, fill, label) in MARKERS.items():
    part = d[d["afroxlmr_class"] == cls]
    if len(part) == 0: continue
    yerr = [100 * (part["gain_afroxlmr"] - part["gain_afroxlmr_lo"]), 100 * (part["gain_afroxlmr_hi"] - part["gain_afroxlmr"])]
    ax.errorbar(part["afroxlmr_tpw"], 100 * part["gain_afroxlmr"], yerr=yerr, fmt=marker, color="black", mfc=fill, ms=5, capsize=2, lw=0.7, label=f"{label} (n = {len(part)})")
yerr = [100 * (d["gain_xlmr"] - d["gain_xlmr_lo"]), 100 * (d["gain_xlmr_hi"] - d["gain_xlmr"])]
ax.errorbar(d["afroxlmr_tpw"] + 0.03, 100 * d["gain_xlmr"], yerr=yerr, fmt="x", color="gray", ms=5, capsize=2, lw=0.7, label="XLM-R base, same tokenizer (n = 12)") # nudged right so the bars do not overlap
OFFSETS = {"ary": (-17, 4), "ibo": (4, -9)} # Cell 2.3's offsets for the two labels that touch
for lang, r in d.iterrows():
    ax.annotate(lang, (r["afroxlmr_tpw"], 100 * r["gain_afroxlmr"]), xytext=OFFSETS.get(lang, (4, 3)), textcoords="offset points", fontsize=7)
ax.axhline(0, color="gray", lw=0.6, ls="--")
ymin = 100 * min(d["gain_afroxlmr_lo"].min(), d["gain_xlmr_lo"].min()) - 2; ymax = 100 * max(d["gain_afroxlmr_hi"].max(), d["gain_xlmr_hi"].max()) + 12 # room for the legend
ax.set_ylim(ymin, ymax)
ax.set_xlabel("AfroXLMR tokens per word on the training tweets", fontsize=8)
ax.set_ylabel("Gain over TF-IDF\n(macro F1 points, mean of 3 seeds)", fontsize=8)
ax.tick_params(labelsize=7); ax.legend(fontsize=6, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "fig_gain_vs_tpw_nautilus.pdf"); fig.savefig(OUT / "fig_gain_vs_tpw_nautilus.png", dpi=300); plt.close(fig)
log("saved results/analysis/fig_gain_vs_tpw_nautilus.pdf and .png")

primary = nau_corr.iloc[0]; ext = nau_corr[nau_corr["kind"] == "extension"].iloc[0]
summary = {"runs": n_runs, "port_check_max_diff": {"table": float(worst), "correlations": float(worst_corr)}, "provenance_checks": provenance["checks"],
           "reproduction": {p: {"identical_languages": int(rep_summary[rep_summary["pipeline"] == p]["identical_scores"].sum()),
                                "same_prediction_share_mean": float(rep[rep["pipeline"] == p]["same_prediction_share"].mean()),
                                "mean_diff": float(rep_summary[rep_summary["pipeline"] == p]["diff"].mean())} for p in OCT_PIPES},
           "primary_rho": {"nautilus": float(primary["rho"]), "ci": [float(primary["ci_lo"]), float(primary["ci_hi"])], "p_perm": float(primary["p_perm"]), "october": float(oct_corr.iloc[0]["rho"])},
           "xlmr_primary_rho": {"rho": float(ext["rho"]), "ci": [float(ext["ci_lo"]), float(ext["ci_hi"])], "p_perm": float(ext["p_perm"])},
           "one_class_runs": one_class[["lang", "pipeline", "seed"]].to_dict("records"),
           "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__}}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
log("saved results/analysis/summary.json")
log("ANALYSIS DONE")
