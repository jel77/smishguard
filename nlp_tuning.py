"""Hyperparameter check for the NLP final project (rubric: regularization, tuning approach).

Runs 5-fold stratified CV on the TRAINING part of the 80/20 split only (the test set is not touched),
with the app's features, for:
  Logistic Regression  C in {0.1, 1, 10, 100}      (smaller C = stronger L2 regularization)
  Linear SVM           C in {0.01, 0.1, 1, 10}
  Decision Tree        max_depth in {4, 8, 16, None}
The app's settings are LR C=1, SVM C=1, DT max_depth=8.
Run:  python nlp_tuning.py   (writes nlp_results/tuning.csv)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

import model

core, extra, _, _ = model.load_data()
train, _ = train_test_split(core, test_size=0.2, stratify=model.strata(core), random_state=42)
train = train.reset_index(drop=True)

GRID = {
    **{("Logistic Regression", f"C={c}"): (lambda c=c: LogisticRegression(C=c, class_weight="balanced", max_iter=2000)) for c in [0.1, 1, 10, 100]},
    **{("SVM", f"C={c}"): (lambda c=c: CalibratedClassifierCV(LinearSVC(C=c, class_weight="balanced", random_state=42), ensemble=False)) for c in [0.01, 0.1, 1, 10]},
    **{("Decision Tree", f"max_depth={d}"): (lambda d=d: DecisionTreeClassifier(class_weight="balanced", max_depth=d, random_state=42)) for d in [4, 8, 16, None]},
}
scores = {k: {"rec": [], "f1": []} for k in GRID}
orig = model.make_models
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
for a, b in skf.split(train, model.strata(train)):
    tr, va = train.iloc[a], train.iloc[b]
    tr, _ = model.add_extra(tr, va, extra)
    model.make_models = lambda: {f"{m}|{s}": f() for (m, s), f in GRID.items()}
    try:
        _, _, _, probs, _ = model.train_and_score(tr, va)
    finally:
        model.make_models = orig
    y = va.label.to_numpy()
    for (m, s) in GRID:
        p = probs[f"{m}|{s}"] >= 0.5
        scores[(m, s)]["rec"].append(recall_score(y, p))
        scores[(m, s)]["f1"].append(f1_score(y, p))
rows = [{"Model": m, "Setting": s, "Recall": f"{np.mean(v['rec']):.3f} ± {np.std(v['rec'], ddof=1):.3f}",
         "F1": f"{np.mean(v['f1']):.3f} ± {np.std(v['f1'], ddof=1):.3f}",
         "App setting": "yes" if s in ("C=1", "max_depth=8") else ""}
        for (m, s), v in scores.items()]
out = pd.DataFrame(rows)
Path("nlp_results").mkdir(exist_ok=True)
out.to_csv("nlp_results/tuning.csv", index=False)
print(out.to_string(index=False))
