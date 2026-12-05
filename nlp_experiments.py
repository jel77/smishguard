"""Experiments for the SmishGuard NLP final project (Parts 2-4).

1. Dataset and language statistics (Part 2)
2. 50 anonymized samples from the shareable sources (Part 2)
3. Held-out test metrics with 95% bootstrap confidence intervals (Part 4 / rubric)
4. Repeated 5x5 cross-validation with 95% confidence intervals, McNemar tests (Part 4)
5. Preprocessing comparison: does adding stop-word removal, stemming or lemmatization
   change the results? Same folds for every variant, McNemar vs the app's pipeline (Part 3)
6. Example predictions on new Taglish / slang / misspelled messages, and the test-set errors (Part 4)

Run:  python nlp_experiments.py  (writes nlp_results/*.csv and prints a summary; ~10-20 min)
"""
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold, train_test_split

import data_loader
import model
import nlp_preprocessing_demo as nd
from features import clean as app_clean, scrambled_count, urls

OUT = Path("nlp_results")
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(42)
CUTOFF = 0.5
N_REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 5


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ data
core, extra, summary, n_conf = model.load_data()
log(f"Core set: {len(core)} messages ({(core.label == 1).sum()} smishing, {(core.label == 0).sum()} legit); "
    f"training-only (Mendeley): {len(extra)}; conflicting templates dropped: {n_conf}")
per_source = core.groupby(["source", "label"]).size().unstack(fill_value=0)
per_source.to_csv(OUT / "per_source.csv")
log(per_source)

# ------------------------------------------------------------------ 1. language statistics
TL_MARKERS = {"ang", "ng", "sa", "mga", "na", "ka", "mo", "po", "ito", "iyong", "yung", "para", "lang",
              "kung", "may", "hindi", "huwag", "wag", "nyo", "namin", "natin", "ngayon", "agad", "dito"}
EN_MARKERS = {"the", "your", "you", "to", "is", "are", "and", "of", "for", "with", "has", "have",
              "will", "please", "account", "now", "here", "click", "claim", "this", "on", "from"}


def lang_of(text):
    toks = set(nd.tokenize(text))
    tl, en = bool(toks & TL_MARKERS), bool(toks & EN_MARKERS)
    return "Taglish (mixed)" if tl and en else "Filipino" if tl else "English" if en else "Other/unclear"


ABBREV = {"u", "ur", "pls", "plz", "txt", "msg", "acct", "ngaun", "lng", "pde", "pwde", "d2", "kc",
          "hrs", "hr", "mins", "nyo", "wag", "otp", "mpin", "atm", "pin", "id", "ref"}
stats_rows = []
for lab, d in core.groupby("label"):
    toks = d.text.map(nd.tokenize)
    langs = d.text.map(lang_of).value_counts(normalize=True)
    stats_rows.append({
        "Class": "Smishing" if lab else "Legit",
        "Messages": len(d),
        "Avg characters": d.text.str.len().mean(),
        "Avg words": toks.map(len).mean(),
        "% with link": d.text.map(lambda t: bool(urls(t))).mean() * 100,
        "% with scrambled spelling": d.text.map(lambda t: scrambled_count(t) > 0).mean() * 100,
        "% with abbreviation": toks.map(lambda ts: bool(set(ts) & ABBREV)).mean() * 100,
        "% ALL-CAPS word (4+ letters)": d.text.map(lambda t: bool(re.search(r"\b[A-Z]{4,}\b", t))).mean() * 100,
        "% Taglish": langs.get("Taglish (mixed)", 0) * 100,
        "% Filipino": langs.get("Filipino", 0) * 100,
        "% English": langs.get("English", 0) * 100,
        "% Other/unclear": langs.get("Other/unclear", 0) * 100,
    })
lang_stats = pd.DataFrame(stats_rows).set_index("Class").round(1)
lang_stats.to_csv(OUT / "language_stats.csv")
log("\nLanguage statistics\n", lang_stats.T)

# most common words per class (stop words removed so content words show)
top = {}
for lab, d in core.groupby("label"):
    c = Counter(t for txt in d.text for t in nd.remove_stopwords(nd.tokenize(app_clean(txt)))
                if t not in ("num", "url"))
    top["Smishing" if lab else "Legit"] = [f"{w} ({n})" for w, n in c.most_common(20)]
pd.DataFrame(top).to_csv(OUT / "top_words.csv", index=False)
log("\nTop words\n", pd.DataFrame(top).head(20))

# spelling variants of the same word in the core set
VARIANTS = {"gcash": r"\bg-?cash\b", "ngayon": r"\bng(a|y)+[uo]n\b|\bngaun\b", "account": r"\bacc(oun)?t\b|\bacc\b",
            "please": r"\bpl(ea)?[sz]e?\b", "huwag": r"\b(huwag|wag|hwag)\b", "i-claim": r"\bi-?claim\b",
            "verify": r"\b(i-)?verif(y|ied|ication)\b", "pwede": r"\b(pwede|pwde|pde|puwede|puede)\b"}
var_rows = []
for k, pat in VARIANTS.items():
    found = Counter(m.group().lower() for t in core.text for m in re.finditer(pat, t, re.I))
    var_rows.append({"Word": k, "Forms found (count)": ", ".join(f"{w} ({n})" for w, n in found.most_common(6))})
pd.DataFrame(var_rows).to_csv(OUT / "spelling_variants.csv", index=False)
log("\nSpelling variants\n", pd.DataFrame(var_rows).to_string())

# ------------------------------------------------------------------ 2. 50 samples (shareable sources only)
PHONE = re.compile(r"(?<!\d)(?:\+?63|0)?9\d{2}[\s-]?\d{3}[\s-]?\d{4}(?!\d)")
LONGNUM = re.compile(r"\d{6,}")


EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def anonymize(t):
    t = EMAIL.sub("<EMAIL>", t)
    t = PHONE.sub("<PHONE>", t)
    t = LONGNUM.sub(lambda m: "<NUM>", t)
    return re.sub(r"\s+", " ", t).strip()


shareable = core[core.source.isin(["sms_taglish.csv", "tagalog-sms.xlsx"])]
# Leave out political campaign texts (labelled "spam" in Tagalog-SMS; discussed as label noise in the
# paper), very long messages (to keep the table readable) and repeats of the same template
shareable = shareable[~shareable.text.str.contains(r"Duterte|Robredo|Governor|Villafuerte|Marcos|Pangilinan|boto|jakol|hubaran|moan", case=False)
                      & (shareable.text.str.len() <= 200)]
shareable = shareable[~shareable.text.str.replace(r"[^A-Za-z ]", "", regex=True).str[:30].duplicated()]
samples = []
for (src, lab), n in {("sms_taglish.csv", 1): 13, ("sms_taglish.csv", 0): 12,
                      ("tagalog-sms.xlsx", 1): 12, ("tagalog-sms.xlsx", 0): 13}.items():
    d = shareable[(shareable.source == src) & (shareable.label == lab)].sample(n, random_state=7)
    samples.append(d.assign(text=d.text.map(anonymize)))
samples = pd.concat(samples).reset_index(drop=True)
samples["language"] = samples.text.map(lang_of)
samples.index += 1
samples[["source", "label", "language", "text"]].to_csv(OUT / "samples_50.csv")
log(f"\n50 samples written ({samples.label.sum()} smishing)")

# ------------------------------------------------------------------ 3. held-out test set + bootstrap CIs
t0 = time.time()
art = model.fit(core, extra)
y = art["y_test"]


def all_metrics(yt, pr):
    tp = int(((pr == 1) & (yt == 1)).sum()); fp = int(((pr == 1) & (yt == 0)).sum())
    fn = int(((pr == 0) & (yt == 1)).sum()); tn = int(((pr == 0) & (yt == 0)).sum())
    acc = (tp + tn) / len(yt)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return np.array([acc, prec, rec, f1])


B = 2000
idx = RNG.integers(0, len(y), size=(B, len(y)))
rows = []
for name, p in art["test_probs"].items():
    pred = (p >= CUTOFF).astype(int)
    point = all_metrics(y, pred)
    boots = np.array([all_metrics(y[i], pred[i]) for i in idx])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    rows.append({"Model": name, **{f"{m}": f"{v:.3f} [{a:.3f}, {b:.3f}]"
                                   for m, v, a, b in zip(["Accuracy", "Precision", "Recall", "F1"], point, lo, hi)},
                 "FN": int(((pred == 0) & (y == 1)).sum()), "FP": int(((pred == 1) & (y == 0)).sum())})
test_table = pd.DataFrame(rows).set_index("Model")
test_table.to_csv(OUT / "test_bootstrap_ci.csv")
log(f"\nHeld-out test set: {art['n_test']} messages, {art['n_train']} training rows "
    f"({art['n_extra']} training-only). 95% bootstrap CI, {B} resamples ({time.time() - t0:.0f}s)\n", test_table)

# per source on the test set
src = art["test_source"]
ps = []
for s in np.unique(src):
    m = src == s
    for name in model.MODEL_NAMES:
        pred = (art["test_probs"][name][m] >= CUTOFF).astype(int)
        a, pr_, r, f = all_metrics(y[m], pred)
        ps.append({"Source": s, "Model": name, "n": int(m.sum()), "Recall": round(r, 3), "F1": round(f, 3),
                   "FN": int(((pred == 0) & (y[m] == 1)).sum()), "FP": int(((pred == 1) & (y[m] == 0)).sum())})
pd.DataFrame(ps).to_csv(OUT / "test_per_source.csv", index=False)
log("\nPer source (test)\n", pd.DataFrame(ps).to_string(index=False))

# top LR words
imp = art["importance"]["Logistic Regression"].sort_values()
pd.DataFrame({"Toward smishing": [f"{k} ({v:+.2f})" for k, v in imp[::-1].head(15).items()],
              "Toward legit": [f"{k} ({v:+.2f})" for k, v in imp.head(15).items()]}).to_csv(OUT / "lr_top_features.csv", index=False)
log("\nLR top features\n", pd.read_csv(OUT / "lr_top_features.csv"))

# ------------------------------------------------------------------ 4. cross-validation + CIs
t0 = time.time()
cv = model.cross_validate(core, extra, n_repeats=N_REPEATS)
table, mean = model.cv_summary(cv, CUTOFF)
# per-fold values -> 95% t-interval of the mean over folds (folds overlap, so this is approximate)
per_fold = []
for run in cv["runs"]:
    for k in range(cv["n_splits"]):
        m = run["fold"] == k
        per_fold.append(model.metrics_table(cv["y"][m], {n: p[m] for n, p in run["oof"].items()}, CUTOFF))
stacked = pd.concat(per_fold)
ci_rows = []
for name, d in stacked.groupby(level=0, sort=False):
    row = {"Model": name}
    for c in ["Accuracy", "Precision", "Recall", "F1"]:
        v = d[c].to_numpy(); mu, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        h = stats.t.ppf(0.975, len(v) - 1) * se
        row[c] = f"{mu:.3f} ± {v.std(ddof=1):.3f} (95% CI {mu - h:.3f}-{mu + h:.3f})"
    ci_rows.append(row)
cv_table = pd.DataFrame(ci_rows).set_index("Model")
cv_table.to_csv(OUT / "cv_ci.csv")
sig = model.cv_significance(cv, CUTOFF)
sig.to_csv(OUT / "cv_mcnemar.csv", index=False)
if cv["perm"] is not None:
    cv["perm"].sort_values(["Model", "Recall drop"], ascending=[True, False]).to_csv(OUT / "perm_importance.csv", index=False)
log(f"\nCV {N_REPEATS}x5 ({time.time() - t0:.0f}s)\n", cv_table, "\n", sig.to_string(index=False))

# ------------------------------------------------------------------ 5. preprocessing comparison
def variant(stop=False, stemming=False, lemma=False, app=True):
    def f(t):
        base = app_clean(t) if app else t.lower()
        if not (stop or stemming or lemma):
            return base
        toks = nd.normalize_tokens(nd.tokenize_keep_hyphens(base))
        if stop:
            toks = nd.remove_stopwords(toks)
        if lemma:
            toks = nd.lemmatize(toks)
        if stemming:
            toks = nd.stem(toks)
        return " ".join(toks)
    return f


VARIANTS_PP = {
    "A. Lowercase only (no app cleaning)": variant(app=False),
    "B. App cleaning (URL/NUM/descramble) - deployed": variant(),
    "C. B + stop-word removal": variant(stop=True),
    "D. B + stemming": variant(stemming=True),
    "E. B + lemmatization": variant(lemma=True),
    "F. B + stop words + stemming": variant(stop=True, stemming=True),
}


def cv_words_only(fn, feats):
    """Same folds as model.cross_validate, with model.clean swapped for `fn`."""
    orig = model.clean
    model.clean = fn
    try:
        out = {"y": core.label.to_numpy(), "runs": [], "n_splits": 5, "perm": None}
        for r in range(N_REPEATS):
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=r)
            oof = {n: np.zeros(len(core)) for n in model.make_models()}
            fold = np.zeros(len(core), dtype=int)
            for k, (a, b) in enumerate(skf.split(core, model.strata(core))):
                tr, te = core.iloc[a], core.iloc[b]
                tr, _ = model.add_extra(tr, te, extra)
                _, _, _, probs, _ = model.train_and_score(tr, te, feats)
                for n, p in probs.items():
                    oof[n][b] = p
                fold[b] = k
            out["runs"].append({"oof": oof, "fold": fold})
        return out
    finally:
        model.clean = orig


pp_rows = []
for feats in ["words", "both"]:
    results = {}
    for vname, fn in VARIANTS_PP.items():
        t0 = time.time()
        vocab = len({w for t in core.text for w in nd.tokenize(fn(t))})
        results[vname] = cv_words_only(fn, feats)
        _, mean_v = model.cv_summary(results[vname], CUTOFF)
        log(f"  [{feats}] {vname}: vocab {vocab}, {time.time() - t0:.0f}s")
        for name in model.MODEL_NAMES:
            row = {"Features": model.FEATURE_SETS[feats], "Preprocessing": vname, "Model": name,
                   "Vocabulary": vocab, "Recall": round(mean_v.loc[name, "Recall"], 3),
                   "Precision": round(mean_v.loc[name, "Precision"], 3), "F1": round(mean_v.loc[name, "F1"], 3)}
            ref = "B. App cleaning (URL/NUM/descramble) - deployed"
            if vname != ref and ref in results:
                yv = results[ref]["y"]
                pvals = [model.mcnemar_p(yv, ra["oof"][name] >= CUTOFF, rb["oof"][name] >= CUTOFF)
                         for ra, rb in zip(results[ref]["runs"], results[vname]["runs"])]
                row["p vs B"] = round(float(np.median(pvals)), 4)
            pp_rows.append(row)
pp = pd.DataFrame(pp_rows)
pp.to_csv(OUT / "preprocessing_comparison.csv", index=False)
log("\nPreprocessing comparison\n", pp.to_string(index=False))

# ------------------------------------------------------------------ 6. example predictions
NEW = [
    ("Nanalo ka ng P5,000 sa GCash Raffle! I-claim mo na ngayon: bit.ly/gcash-prize", 1, "Taglish prize scam with short link"),
    ("Ur BDO acct is l0cked. Pls i-verify ngaun para di ma-deactivate: bdo-secure.top", 1, "abbreviations + scrambled spelling"),
    ("Kumita ng 5k araw-araw sa Sl0ts! Libreng 100 bonus, sali na: bet88.vip", 1, "gambling slang + scrambled spelling"),
    ("Hello po, ito po ang Maya. May problema po sa account nyo, reply YES para ma-fix.", 1, "polite scam, no link"),
    ("Your parcel is on hold. Pay the P35 fee here so it can be delivered: jnt-ph.delivery-fee.click", 1, "delivery scam, English"),
    ("Ma, nasa GCash na yung P500 pambayad sa kuryente. Pa-check na lang po.", 0, "family message with money words"),
    ("BPI: Your OTP is <NUM>. Huwag itong ibigay kahit kanino, kahit sa BPI staff.", 0, "real OTP notice, Taglish"),
    ("Pre libre kita mamaya, nanalo ako sa pustahan kagabi haha", 0, "slang: 'libre', 'nanalo' in a friendly message"),
    ("Claim mo na yung package mo sa lobby, kanina pa dumating", 0, "'claim' used innocently"),
    ("Reminder: Your Globe bill of P1,299 is due on Dec 10. Pay via GlobeOne app.", 0, "real bill reminder"),
]
ex_rows = []
for txt, lab, why in NEW:
    p = model.predict_all(art, txt, "")
    ex_rows.append({"Message": txt, "Expected": "Smishing" if lab else "Legit", "Challenge": why,
                    **{n: round(v, 3) for n, v in p.items()},
                    "LR verdict": ("Smishing" if p["Logistic Regression"] >= CUTOFF else "Legit"),
                    "LR correct": (p["Logistic Regression"] >= CUTOFF) == bool(lab),
                    "Models correct": sum((v >= CUTOFF) == bool(lab) for v in p.values())})
ex = pd.DataFrame(ex_rows)
ex.to_csv(OUT / "new_examples.csv", index=False)
log("\nNew examples\n", ex.drop(columns="Message").to_string())

# errors on the held-out test set from shareable sources (ASEA text is not reproduced)
tr_, te_ = train_test_split(core, test_size=0.2, stratify=model.strata(core), random_state=42)
te_ = te_.reset_index(drop=True)
err = []
for name in model.MODEL_NAMES:
    pred = art["test_probs"][name] >= CUTOFF
    for i in np.where(pred != (te_.label.to_numpy() == 1))[0]:
        err.append({"Model": name, "Source": te_.source[i], "True": "Smishing" if te_.label[i] else "Legit",
                    "Prob": round(float(art["test_probs"][name][i]), 3), "Sender": te_.sender[i],
                    "Text": te_.text[i] if te_.source[i] != "asea_sms_scam_detection_raw_dataset.csv" else "(ASEA, not reproduced)"})
pd.DataFrame(err).to_csv(OUT / "test_errors.csv", index=False)
log(f"\nTest-set errors: {len(err)} (written to test_errors.csv)")
