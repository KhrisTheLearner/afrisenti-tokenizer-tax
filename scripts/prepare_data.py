# scripts/prepare_data.py: notebook Cells 1.1 and 1.2 as one script, so a Kubernetes Job can rebuild the data on Nautilus. CPU only.
# It rebuilds the two files that the grid script needs and that git ignores because they hold the tweets:
#   data/afrisenti_normalized.parquet (Cell 1.1) and data/kin_test_retyped.csv (Cell 1.2).
# All checks on the data run before anything is written. If one fails, the script stops with exit code 1 and writes nothing, so the Job shows Failed.
# It prints counts only, never a tweet, so its log can be kept in the repository as evidence.
# Usage, from the repository folder: python scripts/prepare_data.py
# TOKTAX_WORK_DIR names the folder for the outputs: a folder on the PVC on Nautilus, a folder outside the repository on your machine (SETUP.md).
import hashlib, json, os, platform, random, re, resource, socket, sys, time
from pathlib import Path
import pandas as pd
import pyarrow, datasets, huggingface_hub
from datasets import load_dataset
from huggingface_hub import HfApi

T0 = time.time() # the start, for the timings
datasets.disable_progress_bars() # no progress bars in the Job log
huggingface_hub.utils.disable_progress_bars() # nor while the files download

ROOT = Path(__file__).resolve().parents[1] # the repository folder, one level above scripts/, as in run_grid.py: the code and the reference files, read only
WORK = Path(os.environ.get("TOKTAX_WORK_DIR", ROOT)).expanduser().resolve() # where the outputs go; on Nautilus a folder on the PVC, so the image's files are never hidden
if WORK == ROOT: # the repository holds October's files, read only; the grid and the analysis need the same folder as this script
    sys.exit("TOKTAX_WORK_DIR is not set, or it is the repository folder: set it to a folder outside the repository (see SETUP.md)")
AUDIT_PATH = ROOT / "data" / "afrisenti_audit.csv" # Cell 1.1's counts from October, kept in git: the reference this run must match, read only
NORM_PATH = WORK / "data" / "afrisenti_normalized.parquet" # output 1: every tweet with its normalized text; ignored by git
RETYPED_PATH = WORK / "data" / "kin_test_retyped.csv" # output 2: the retyped Kinyarwanda test set; ignored by git
CHECK_PATH = WORK / "results" / "prepare_data_check.json" # output 3: a short summary of this run, counts and file hashes only, safe to commit

def code_commit(): # the commit of the code that runs: the image sets CODE_COMMIT; in a git folder, .git/HEAD names the branch, whose commit is in .git or in packed-refs
    if os.environ.get("CODE_COMMIT"): return os.environ["CODE_COMMIT"]
    git = ROOT / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref: "): return head # a detached HEAD holds the commit itself
        ref = head[5:]
        if (git / ref).is_file(): return (git / ref).read_text().strip()
        for line in (git / "packed-refs").read_text().splitlines(): # after git gc, branch commits live here
            if line.endswith(" " + ref): return line.split()[0]
    except OSError: # no .git folder, as in the image
        pass
    return "unknown"

REPO = "shmuhammad/AfriSenti-twitter-sentiment" # the dataset on the Hugging Face Hub
LANGS = ["kin", "swa", "tso", "arq", "por", "twi", "pcm", "ary", "amh", "yor", "ibo", "hau"] # kin first, then the order the grid will run
SPLITS = ["train", "validation", "test"] # the official splits, no resampling
SHORT = {"train": "train", "validation": "val", "test": "test"} # short split names for the column labels
LABEL_NAMES = ["positive", "neutral", "negative"] # the ClassLabel names for ids 0, 1, 2
VERSION_COLS = ["parquet_commit", "pandas", "pyarrow", "datasets", "huggingface_hub"] # the provenance columns Cell 1.1 added to the audit file

SIZES = {"amh": (5984, 1497, 1999), "arq": (1651, 414, 958), "ary": (5583, 494, 2961), "hau": (14172, 2677, 5303),
         "ibo": (10192, 1841, 3682), "kin": (3302, 827, 1026), "pcm": (5121, 1281, 4154), "por": (3063, 767, 3662),
         "swa": (1810, 453, 748), "tso": (804, 203, 254), "twi": (3481, 388, 949), "yor": (8522, 2090, 4515)} # train, validation, test rows measured on 26 September

EXPECTED_KIN = {"mention_runs": 1621, "links": 1607, "text_changed": 2950,
                "val_in_train": 32, "val_in_train_difflabel": 7, "test_in_train": 29, "test_in_train_difflabel": 7,
                "test_in_val": 8, "train_removed": 61, "train_dup_rows": 86, "train_dup_texts": 43, "train_dup_conflicts": 9,
                "train_final": 3241, "train_positive": 883, "train_neutral": 1237, "train_negative": 1121,
                "val_positive": 225, "val_neutral": 315, "val_negative": 287,
                "test_positive": 278, "test_neutral": 393, "test_negative": 355} # printed by cell 1.1 of my e501 notebook, version 11

EXPECTED_RETYPED = {"changed": 1026, "apostrophe_dropped": 303, "forced": 1, "words": 14188, "words_changed": 2679,
                    "user": 818, "user_changed": 0, "curly_left": 0} # printed by Cell 1.2 in October

APOSTROPHES = {"straight": "'", # ' the only apostrophe the e301 rule removes
               "curly": "’", # ’ as in n’umuryango
               "other": "‘`´ʼ"} # ‘ ` ´ ʼ look-alikes, such as the backtick in y`isahu (a kin tweet printed in my e301 cell 2.1)

def check(ok, msg):
    if not ok: # an assert would vanish under python -O; this cannot
        sys.exit(f"CHECK FAILED: {msg}") # prints the message to stderr and ends the script with exit code 1

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True) # flush so kubectl logs shows each line at once

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block) # 1 MB at a time
    return h.hexdigest()

def write_then_rename(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial") # a temporary name in the same folder
    write(tmp) # the whole file is written under the temporary name first
    os.replace(tmp, path) # then renamed in one step, so a pod killed halfway never leaves a cut file under the real name

# ---------- the pinned data commit and the library versions ----------
reference = pd.read_csv(AUDIT_PATH) # October's audit, one row per language
commits = reference["parquet_commit"].unique() # Cell 1.1 wrote the commit it loaded on every row
check(len(commits) == 1 and len(str(commits[0])) == 40, f"expected one full commit id in {AUDIT_PATH.name}, found {commits}")
SHA = str(commits[0]) # the pinned commit, the one run_grid.py records on every row; Cell 1.1 asked the Hub for the branch instead
TODAY = HfApi().dataset_info(REPO, revision="refs/convert/parquet").sha # where the parquet branch points now, for the log only
log(f"parquet commit pinned to {SHA}; the branch points to {TODAY} today" + ("" if TODAY == SHA else ", so the Hub has moved on and the pinned commit is used"))

VERSIONS = {"python": platform.python_version(), "pandas": pd.__version__, "pyarrow": pyarrow.__version__,
            "datasets": datasets.__version__, "huggingface_hub": huggingface_hub.__version__} # this run's versions, saved in the summary
october = reference.iloc[0][VERSION_COLS[1:]].astype(str).to_dict() # the library versions Cell 1.1 ran with
moved = {k: (VERSIONS[k], v) for k, v in october.items() if VERSIONS[k] != v} # (now, October) for every version that differs
log(f"versions {VERSIONS}" + (f"; different from October, so the counts below decide: {moved}" if moved else "; the libraries match October"))

# ---------- Cell 1.1: load, normalize and count the twelve languages ----------
WRAPPED = re.compile(r"^'(.*)'$", re.DOTALL) # a tweet whose first and last characters are straight quotes
MENTION_RUN = re.compile(r"(@user\b)(?:\s*@user\b)+", re.IGNORECASE) # a first @user followed by one or more @user
URL = re.compile(r"https?://\S+") # a link, up to the next space
SPACES = re.compile(r"\s+") # any run of whitespace

def normalise(text):
    text = WRAPPED.sub(r"\1", text.strip()) # drop the wrapping pair of quotes, a file artifact of the amh test split
    text = MENTION_RUN.sub(r"\1", text) # keep the first mention, drop the ones that follow it
    text = URL.sub("http", text) # every link becomes the token http
    return SPACES.sub(" ", text).strip() # single spaces, nothing at the ends

def audit(lang):
    base = f"hf://datasets/{REPO}@{SHA}/{lang}" # this language's parquet files, pinned to that commit
    ds = load_dataset("parquet", data_files={s: f"{base}/{s}/*.parquet" for s in SPLITS}) # the three splits
    frames = [] # one DataFrame per split
    for s in SPLITS:
        feat = ds[s].features["label"] # the type of the label column
        check(getattr(feat, "names", None) == LABEL_NAMES, f"{lang} {s}: label feature is {feat}") # a ClassLabel with the same three names in the same order
        frames.append(ds[s].to_pandas().assign(split=s)) # the split as a DataFrame, its name in a new column
    data = pd.concat(frames, ignore_index=True) # all tweets of the language, splits in the released order
    sizes = tuple(int((data["split"] == s).sum()) for s in SPLITS) # rows per split as loaded
    check(sizes == SIZES[lang], f"{lang}: loaded {sizes}, measured {SIZES[lang]} on 26 September") # the same files as the source check
    check(data["label"].isin([0, 1, 2]).all(), f"{lang}: a label id outside 0, 1, 2") # no missing or extra label
    check(data["tweet"].map(lambda t: isinstance(t, str)).all(), f"{lang}: a tweet that is not text") # no missing tweet
    data["label_name"] = data["label"].map(dict(enumerate(LABEL_NAMES))) # the label as a word
    data["text"] = data["tweet"].map(normalise) # the e501 normalization on every tweet, plus the quote rule
    row = {"lang": lang, "train_raw": sizes[0], "val": sizes[1], "test": sizes[2]} # this language's line in the table

    row["mention_runs"] = int(data["tweet"].map(lambda t: bool(MENTION_RUN.search(t))).sum()) # tweets where a run of mentions was collapsed
    row["links"] = int(data["tweet"].map(lambda t: bool(URL.search(t))).sum()) # tweets where a link was replaced
    row["text_changed"] = int((data["tweet"] != data["text"]).sum()) # tweets the normalization changed in any way, spaces included
    row["empty_after_norm"] = int((data["text"] == "").sum()) # tweets with nothing left after normalization
    for s in SPLITS:
        row[f"wrapped_{SHORT[s]}"] = int(data.loc[data["split"] == s, "tweet"].map(lambda t: bool(WRAPPED.match(t.strip()))).sum()) # tweets the quote rule unwrapped

    train_mask = data["split"] == "train" # the training rows as released
    train_texts = set(data.loc[train_mask, "text"]) # every normalized training text
    train_pairs = set(zip(data.loc[train_mask, "text"], data.loc[train_mask, "label"])) # every (text, label) pair in train
    for s in ["validation", "test"]:
        part = data[data["split"] == s] # one evaluation split
        dup = part[part["text"].isin(train_texts)] # its tweets whose normalized text is also in train
        n_same = sum((t, l) in train_pairs for t, l in zip(dup["text"], dup["label"])) # copies whose label also goes with that text in train
        row[f"{SHORT[s]}_in_train"] = len(dup) # copies in train
        row[f"{SHORT[s]}_in_train_difflabel"] = len(dup) - n_same # copies whose label never goes with that text in train
    val_texts = set(data.loc[data["split"] == "validation", "text"]) # every normalized validation text
    row["test_in_val"] = int(data.loc[data["split"] == "test", "text"].isin(val_texts).sum()) # test tweets also in validation, both kept as published

    eval_texts = set(data.loc[~train_mask, "text"]) # every validation and test text
    drop = train_mask & data["text"].isin(eval_texts) # training rows that copy an evaluation tweet
    data.loc[drop, "split"] = "train_removed" # set aside, as in e501
    train_final = data[data["split"] == "train"] # the training set the models will see
    dup_train = train_final[train_final.duplicated("text", keep=False)] # every training row whose text appears more than once
    row["train_removed"] = int(drop.sum()) # rows removed from train
    row["train_dup_rows"] = len(dup_train) # rows that share their text with another training row
    row["train_dup_texts"] = int(dup_train["text"].nunique()) # how many distinct texts those rows hold
    row["train_dup_conflicts"] = int((dup_train.groupby("text")["label"].nunique() > 1).sum()) # texts that carry two or more labels, kept
    row["train_final"] = len(train_final) # the final training size

    for s in SPLITS:
        counts = data.loc[data["split"] == s, "label"].value_counts() # tweets per label id; train is now the final training set
        for i, name in enumerate(LABEL_NAMES):
            row[f"{SHORT[s]}_{name}"] = int(counts.get(i, 0)) # for example train_positive
    for name, chars in APOSTROPHES.items():
        for s in SPLITS:
            texts = data.loc[data["split"] == s, "text"] # normalized text, the input the retyping rules will see
            row[f"{name}_{SHORT[s]}"] = int(texts.map(lambda t: any(c in t for c in chars)).sum()) # tweets holding at least one of these characters
    return row, data.assign(lang=lang)[["lang", "split", "label", "label_name", "tweet", "text"]] # the counts, and the tweets with their normalized text

rows, parts = [], [] # one dictionary of counts per language, and one DataFrame of tweets per language
for lang in LANGS:
    t = time.time()
    row, part = audit(lang) # load, normalize and count one language
    rows.append(row); parts.append(part)
    log(f"{lang}: {row['train_final']} training tweets after the copies are removed, {row['wrapped_train'] + row['wrapped_val'] + row['wrapped_test']} tweets unwrapped ({time.time() - t:.0f} s)")
    if lang == "kin":
        diff = {k: (row[k], v) for k, v in EXPECTED_KIN.items() if row[k] != v} # every count that differs, as (found, expected)
        check(not diff, f"kin does not reproduce e501, so the run stops here: {diff}")
        log(f"kin reproduces all {len(EXPECTED_KIN)} e501 counts, so the other eleven languages follow")

audit_df = pd.DataFrame(rows).set_index("lang") # this run's counts, one row per language
october_counts = reference.set_index("lang").drop(columns=VERSION_COLS) # October's counts, the same 38 measures
check(audit_df.index.tolist() == october_counts.index.tolist() and audit_df.columns.tolist() == october_counts.columns.tolist(),
      "the languages or measures differ from the October audit file")
differ = [f"{lang}.{col}: {audit_df.at[lang, col]} now, {october_counts.at[lang, col]} in October"
          for lang in LANGS for col in audit_df.columns if audit_df.at[lang, col] != october_counts.at[lang, col]] # every count that moved
check(not differ, f"{len(differ)} counts differ from the October audit, the first ones: {differ[:10]}")
log(f"all {audit_df.size} counts match the October audit ({len(LANGS)} languages x {audit_df.shape[1]} measures)")
table = audit_df.T # one row per measure, one column per language
table["all"] = table.sum(axis=1) # the twelve languages together
print(table.to_string(), flush=True)

# ---------- Cell 1.2: the retyped Kinyarwanda test set ----------
SEED = 42 # the seed of e301 and e501
DROP = "'’" # decision 1: the characters the apostrophe rule removes, the straight apostrophe ' as in e301 and the curly one ’ (a logged change: the retyped set carries no apostrophe at all)
PROTECTED = {"@user", "http"} # decision 2: placeholders the rules leave alone; set() lets them change as in e301

kin = parts[0] # kin ran first, with the same normalization Cell 1.2 applied (no kin tweet is wrapped in quotes)
test = kin[kin["split"] == "test"].reset_index(drop=True) # the 1,026 test tweets in the released order, numbered from 0 as in Cell 1.2

noise_rng = random.Random(SEED) # one random stream for the whole test set, as in e301
ABBREV = {"kandi": "kdi", "cyangwa": "cg", # seen in the corpus
          "ariko": "ark", "kubera": "kbr", "gusa": "gsa", "neza": "nza"}
VOWELS = "aeiou"

def stretch(w): return w + w[-1] * 2 if w[-1].lower() in VOWELS else w # cyane -> cyaneee
def drop_vowel(w):
    inner = [i for i, ch in enumerate(w[1:-1], 1) if ch.lower() in VOWELS] # positions of the inner vowels
    return w if len(w) < 6 or not inner else (lambda i: w[:i] + w[i+1:])(noise_rng.choice(inner)) # one inner vowel dropped, words under six letters untouched
def swap_adjacent(w):
    if len(w) < 5: return w # words under five letters untouched
    i = noise_rng.randrange(1, len(w) - 2); return w[:i] + w[i+1] + w[i] + w[i+2:] # two inner neighbors swapped

def drop_apostrophes(text):
    for c in DROP: text = text.replace(c, "") # the first e301 rule, now for both apostrophes
    return text

def add_noise(text):
    base = drop_apostrophes(text) # apostrophes dropped before the word rules run
    for _ in range(10): # up to ten passes, until something changes
        out, changed = [], base != text
        for w in base.split():
            lw = w.lower()
            if lw in PROTECTED: out.append(w); continue # a placeholder stays as it is
            if lw in ABBREV and noise_rng.random() < 0.8:
                out.append(ABBREV[lw]); changed = True; continue # the texting abbreviation, eight times in ten
            r = noise_rng.random()
            if r < 0.10: nw = stretch(w)
            elif r < 0.20: nw = drop_vowel(w)
            elif r < 0.27: nw = swap_adjacent(w)
            else: nw = w
            changed |= nw != w; out.append(nw)
        if changed: return " ".join(out), False # retyped by the rules
    free = [i for i, w in enumerate(out) if w.lower() not in PROTECTED] # the words the fallback may change
    if not free: return " ".join(out), False # nothing but placeholders, left as it is
    out[free[-1]] = stretch(out[free[-1]] + "e") # fallback: force one change on the last ordinary word, as in e301
    return " ".join(out), True

retyped = test["text"].map(add_noise) # (retyped text, whether the fallback was needed), in the released order
test["retyped"] = retyped.map(lambda r: r[0])
test["forced"] = retyped.map(lambda r: r[1])
test["changed"] = test["retyped"] != test["text"] # the column that says whether each tweet changed
test["apostrophe_dropped"] = test["text"].map(lambda t: any(c in t for c in DROP)) # tweets the first rule touched
out = test.reset_index().rename(columns={"index": "idx"})[["idx", "label", "label_name", "tweet", "text", "retyped", "changed", "apostrophe_dropped", "forced"]]

base_words = test["text"].map(lambda t: drop_apostrophes(t).split()) # the words each tweet had when the word rules ran
new_words = test["retyped"].map(lambda t: t.split()) # the words of each retyped tweet
check((base_words.map(len) == new_words.map(len)).all(), "a word rule changed the number of words") # every word rule keeps one word as one word
found = {"changed": int(out["changed"].sum()), "apostrophe_dropped": int(out["apostrophe_dropped"].sum()), "forced": int(out["forced"].sum()),
         "words": int(base_words.map(len).sum()), # words when the word rules ran
         "words_changed": int(sum(sum(a != b for a, b in zip(ws, ns)) for ws, ns in zip(base_words, new_words))), # words the word rules changed, apostrophes aside
         "user": int(base_words.map(lambda ws: sum(w.lower() == "@user" for w in ws)).sum()), # @user placeholders in the test set
         "user_changed": int(sum(sum(a.lower() == "@user" and a != b for a, b in zip(ws, ns)) for ws, ns in zip(base_words, new_words))),
         "curly_left": int(test["retyped"].map(lambda t: "’" in t).sum())} # tweets that still hold a curly apostrophe after retyping
diff = {k: (found[k], v) for k, v in EXPECTED_RETYPED.items() if found[k] != v} # every count that differs, as (found, expected)
check(not diff, f"the retyped set differs from Cell 1.2's: {diff}")
log(f"the retyped set reproduces all {len(EXPECTED_RETYPED)} Cell 1.2 counts: {found['changed']} of {len(out)} tweets changed, {found['words_changed']} of {found['words']} words")

# ---------- every check passed: write the files, read them back, save the summary ----------
normalized = pd.concat(parts, ignore_index=True) # all 106,828 tweets, the removed training rows marked train_removed
check(len(normalized) == sum(sum(SIZES[l]) for l in LANGS), f"{len(normalized)} rows instead of {sum(sum(SIZES[l]) for l in LANGS)}")
write_then_rename(NORM_PATH, lambda p: normalized.to_parquet(p, index=False))
write_then_rename(RETYPED_PATH, lambda p: out.to_csv(p, index=False))

back = pd.read_parquet(NORM_PATH) # read back
check(back.equals(normalized), "the normalized file does not read back the same")
back_retyped = pd.read_csv(RETYPED_PATH) # read back
check(back_retyped.shape == out.shape and int(back_retyped["changed"].sum()) == found["changed"], "the retyped file does not read back")

summary = {"script": "scripts/prepare_data.py",
           "code_commit": code_commit(),
           "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": socket.gethostname(), # on Kubernetes the host name is the pod name
           "seconds": round(time.time() - T0, 1), "peak_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024)), # ru_maxrss is in kilobytes on Linux, in bytes on macOS
           "parquet_commit": SHA, "parquet_branch_today": TODAY, "versions": VERSIONS,
           "checks_passed": {"sizes": len(SIZES), "expected_kin": len(EXPECTED_KIN), "october_audit": int(audit_df.size), "expected_retyped": len(EXPECTED_RETYPED)},
           "rows_per_split": {k: int(v) for k, v in back["split"].value_counts().items()},
           "outputs": {p.relative_to(WORK).as_posix(): {"rows": n, "sha256": sha256(p)} for p, n in [(NORM_PATH, len(back)), (RETYPED_PATH, len(back_retyped))]}}
write_then_rename(CHECK_PATH, lambda p: p.write_text(json.dumps(summary, indent=2) + "\n"))
for name, info in summary["outputs"].items():
    log(f"saved {name}: {info['rows']} rows, sha256 {info['sha256']}")
log(f"saved {CHECK_PATH.relative_to(WORK).as_posix()}; all checks passed in {summary['seconds']} s, peak memory {summary['peak_memory_mb']} MB")
