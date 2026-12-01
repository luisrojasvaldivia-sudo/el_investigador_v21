"""Surrogate trained on data disjoint from every reported search: 1 000 random
feasible genotypes at N=10 drawn with seeds 100-199, expanded once, plus the
exhaustive N=7 landscape.  Writes the model and the training set."""
import csv, json, os, sys, pickle, resource
resource.setrlimit(resource.RLIMIT_AS, (2_500_000_000, 2_500_000_000))
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from antidio.encoding import random_genotype, predict, evaluate, MAX_DELTA, Genotype
from antidio.surrogate import features, fit, genotype_from_row
from antidio.qd import Cache
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

D = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
N, H0, TARGET = 10, 30, 1000
keys, gens, ys = set(), [], []
rows = []
for seed in range(100, 200):
    rng = np.random.default_rng(seed)
    while len(gens) < TARGET * (seed - 99) / 100:
        g = random_genotype(N, rng)
        if predict(g)[1] > MAX_DELTA:
            continue
        k = json.dumps(g.key())
        if k in keys:
            continue
        keys.add(k)
        try:
            s = evaluate(g, H0)
        except (MemoryError, RecursionError):
            continue
        gens.append(g); ys.append(np.log10(s[2]))
        rows.append(dict(N=N, blocks="-".join(map(str, g.blocks)), subst="".join(map(str, g.subst)),
                         counter=g.counter, aggregate=g.aggregate, nu=s[0], delta=s[1], monomials=s[2], coef_bits=s[3], seed=seed))
    if seed % 10 == 0:
        print(seed, len(gens), flush=True)
with open(os.path.join(D, "surrogate_train_N10_disjoint.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
ex = list(csv.DictReader(open(os.path.join(D, "exhaustive_N7.csv"))))
g7 = [genotype_from_row(r) for r in ex]; y7 = np.log10([float(r["monomials"]) for r in ex])
ys = np.array(ys)
tr, te = train_test_split(np.arange(len(gens)), test_size=0.3, random_state=0)
m = fit(g7 + [gens[i] for i in tr], np.concatenate([y7, ys[tr]]))
Xte = np.stack([features(gens[i]) for i in te])
out = dict(n_disjoint=len(gens), holdout_N10=dict(n_test=len(te), r2=float(r2_score(ys[te], m.predict(Xte))),
           mae_log10=float(mean_absolute_error(ys[te], m.predict(Xte)))))
m_all = fit(g7 + gens, np.concatenate([y7, ys]))
pickle.dump(m_all, open(os.path.join(D, "surrogate_mlp_disjoint.pkl"), "wb"))
# overlap check against the search caches
cache = json.load(open(os.path.join(D, "cache_N10.json")))
out["overlap_with_search_cache"] = len(keys & set(cache))
json.dump(out, open(os.path.join(D, "surrogate_disjoint_metrics.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
