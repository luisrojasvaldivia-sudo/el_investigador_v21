"""Exhaustive evaluation of every feasible encoding genotype at horizon N=7
(the hydra instance h0=10 halts at exactly N=7, so soundness is checked on it).
Writes data/processed/exhaustive_N7.csv incrementally."""
import csv, os, sys, time
from itertools import product
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from antidio.encoding import Genotype, predict, evaluate, witness

N, H0, CAP = 7, 10, 16
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "exhaustive_N7.csv")


def comps(n):
    if n == 0:
        yield []
        return
    for m in range(1, min(4, n) + 1):
        for c in comps(n - m):
            yield [m] + c


def all_genotypes():
    for c in comps(N):
        for s in product([0, 1], repeat=len(c)):
            for ctr in ["sum", "running"]:
                for ag in [0, 1]:
                    g = Genotype(N, c, list(s), ctr, ag)
                    if predict(g)[1] <= CAP:
                        yield g


def work(g):
    t = time.time()
    nu, delta, mono, bits = evaluate(g, H0)
    res = witness(g, H0)
    pn, pd = predict(g)
    return dict(N=N, blocks="-".join(map(str, g.blocks)), subst="".join(map(str, g.subst)),
                counter=g.counter, aggregate=g.aggregate, nu=nu, delta=delta, monomials=mono,
                coef_bits=bits, pred_nu=pn, pred_delta=pd, witness_ok=int(all(v == 0 for v in res)),
                seconds=round(time.time() - t, 3))


if __name__ == "__main__":
    gens = list(all_genotypes())
    print("genotypes:", len(gens), flush=True)
    fields = ["N", "blocks", "subst", "counter", "aggregate", "nu", "delta", "monomials",
              "coef_bits", "pred_nu", "pred_delta", "witness_ok", "seconds"]
    with open(OUT, "w", newline="") as f, Pool(2) as pool:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, row in enumerate(pool.imap_unordered(work, gens, chunksize=4)):
            w.writerow(row)
            if i % 200 == 0:
                f.flush()
                print(i, row, flush=True)
    print("done")
