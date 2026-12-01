"""MLP surrogate predicting log10(monomials) from genotype features.
Trained on the exhaustive N=7 landscape and on cached N=10 evaluations;
used only to rank candidate mutations before paying a real evaluation."""
from __future__ import annotations
import pickle
import numpy as np
from .encoding import Genotype, predict


def features(g: Genotype) -> np.ndarray:
    nb = len(g.blocks)
    hist = [g.blocks.count(m) for m in (1, 2, 3, 4)]
    pn, pd = predict(g)
    # degree profile: predicted degree of h entering each block
    d_h, prof = 0, []
    for b, (m, s) in enumerate(zip(g.blocks, g.subst)):
        d_e = max(d_h, 1)
        prof.append(2 ** m * d_e)
        d_F = (2 ** m - 1) * d_e if m > 1 else d_e
        d_h = d_F if (s or b == nb - 1) else 1
    return np.array([g.N, nb, *hist, sum(g.subst), int(g.counter == "running"), g.aggregate,
                     pn, pd, np.log(pd), np.mean(prof), np.max(prof), np.sum(np.log(prof))], float)


def genotype_from_row(row) -> Genotype:
    return Genotype(int(row["N"]), [int(x) for x in row["blocks"].split("-")],
                    [int(c) for c in row["subst"]], row["counter"], int(row["aggregate"]))


def fit(gens, y, seed=0):
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    X = np.stack([features(g) for g in gens])
    model = make_pipeline(StandardScaler(),
                          MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=3000, random_state=seed,
                                       early_stopping=True, n_iter_no_change=50))
    model.fit(X, y)
    return model


def load_surrogate(path):
    model = pickle.load(open(path, "rb"))
    return lambda gens: model.predict(np.stack([features(g) for g in gens])) * -1.0   # higher = better
