"""Train the MLP surrogate on the exhaustive N=7 landscape (plus any cached
N=10 evaluations), report held-out accuracy and cross-horizon transfer,
and save the model for surrogate-assisted MAP-Elites."""
import csv, json, os, sys, pickle
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from antidio.surrogate import features, fit, genotype_from_row
from antidio.encoding import Genotype
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.linear_model import Ridge

ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
rows = list(csv.DictReader(open(os.path.join(ROOT, "exhaustive_N7.csv"))))
g7 = [genotype_from_row(r) for r in rows]
y7 = np.log10([float(r["monomials"]) for r in rows])

out = {}
tr, te, ytr, yte = train_test_split(np.arange(len(g7)), y7, test_size=0.3, random_state=0)
m = fit([g7[i] for i in tr], ytr)
Xte = np.stack([features(g7[i]) for i in te])
out["N7_holdout"] = dict(n_train=len(tr), n_test=len(te), r2=float(r2_score(yte, m.predict(Xte))),
                         mae_log10=float(mean_absolute_error(yte, m.predict(Xte))))
# linear baseline on the same features (ablation: is the MLP needed?)
Xtr = np.stack([features(g7[i]) for i in tr])
lin = Ridge(alpha=1.0).fit(Xtr, ytr)
out["N7_holdout_ridge"] = dict(r2=float(r2_score(yte, lin.predict(Xte))),
                               mae_log10=float(mean_absolute_error(yte, lin.predict(Xte))))

# transfer to N=10 cache if available
cpath = os.path.join(ROOT, "cache_N10.json")
if os.path.exists(cpath):
    cache = json.load(open(cpath))
    g10, y10 = [], []
    for k, v in cache.items():
        if v is None:
            continue
        N, blocks, subst, counter, agg = json.loads(k)
        g10.append(Genotype(N, list(blocks), list(subst), counter, agg)); y10.append(np.log10(v[2]))
    X10 = np.stack([features(g) for g in g10]); y10 = np.array(y10)
    out["transfer_N7_to_N10"] = dict(n=len(g10), r2=float(r2_score(y10, m.predict(X10))),
                                     mae_log10=float(mean_absolute_error(y10, m.predict(X10))))
    # in-distribution accuracy at N=10 when N=10 data are available (70/30 split)
    tr10, te10 = train_test_split(np.arange(len(g10)), test_size=0.3, random_state=0)
    m_j = fit(g7 + [g10[i] for i in tr10], np.concatenate([y7, y10[tr10]]))
    X10te = np.stack([features(g10[i]) for i in te10])
    out["joint_N10_holdout"] = dict(n_train_N10=len(tr10), n_test=len(te10), r2=float(r2_score(y10[te10], m_j.predict(X10te))),
                                    mae_log10=float(mean_absolute_error(y10[te10], m_j.predict(X10te))))
    # retrain on both horizons for the assisted search
    m_all = fit(g7 + g10, np.concatenate([y7, y10]))
    out["joint_model"] = dict(n=len(g7) + len(g10))
else:
    m_all = fit(g7, y7)
pickle.dump(m_all, open(os.path.join(ROOT, "surrogate_mlp.pkl"), "wb"))
json.dump(out, open(os.path.join(ROOT, "surrogate_metrics.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
