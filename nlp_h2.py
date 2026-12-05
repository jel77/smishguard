"""H2 check: words only vs hand-made only vs both, same 5x5 folds, McNemar against both."""
import model
core, extra, _, _ = model.load_data()
cvs = {fs: model.cross_validate(core, extra, n_repeats=5, features=fs) for fs in ["both", "words", "hand"]}
t = model.feature_set_table(cvs, 0.5)
t.to_csv("nlp_results/feature_sets_h2.csv")
print(t.to_string())
