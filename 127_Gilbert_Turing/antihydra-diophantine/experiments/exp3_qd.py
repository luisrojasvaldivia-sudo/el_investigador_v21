"""Quality-diversity illumination of the (nu, delta) grid: MAP-Elites vs
random search vs greedy hill climbing, 30 seeds, fixed evaluation budget.
Usage: python exp3_qd.py N h0 budget seeds [surrogate_model.pkl]"""
import csv, json, os, sys, time, pickle, resource
resource.setrlimit(resource.RLIMIT_AS, (2_500_000_000, 2_500_000_000))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from antidio.qd import Cache, Evaluator, run

N, H0, BUDGET, SEEDS = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
SURR = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else None
SEED0 = int(sys.argv[6]) if len(sys.argv) > 6 else 0          # seed range [SEED0, SEED0+SEEDS)
PART = sys.argv[7] if len(sys.argv) > 7 else ""                 # suffix for parallel partial runs
ACC = sys.argv[8] if len(sys.argv) > 8 else "genotype"          # budget accounting
ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
cache = Cache(os.path.join(ROOT, f"cache_N{N}{PART}.json"))

surrogate = None
algos = ["mapelites", "random", "greedy"]
tag = "" if ACC == "genotype" else "_prop"
if SURR:
    from antidio.surrogate import load_surrogate
    surrogate = load_surrogate(SURR)
    algos = ["mapelites_surrogate", "mapelites"]
    tag = "_surr" + ("" if ACC == "genotype" else "_prop")

rows, traces = [], []
t0 = time.time()
for algo in algos:
    for seed in range(SEED0, SEED0 + SEEDS):
        use_s = algo.endswith("_surrogate")
        ev = Evaluator(cache, H0, surrogate if use_s else None, cache_only=(N == 7))
        arch, trace = run(algo.replace("_surrogate", ""), N, ev, BUDGET, seed, n_cand=5 if use_s else 1, accounting=ACC)
        m = arch.metrics()
        rows.append(dict(N=N, algorithm=algo, seed=seed, failed=ev.failed, evaluations=ev.evaluations, proposals=ev.proposals, repeated=ev.repeated, restarts=ev.restarts, accounting=ACC, **m))
        for ev_count, mm in trace:
            traces.append(dict(N=N, algorithm=algo, seed=seed, evaluations=ev_count, **mm))
        cache.save()
        print(algo, seed, m, f"{time.time()-t0:.0f}s cache={len(cache.d)}", flush=True)
    # archive of last seed for plotting
    with open(os.path.join(ROOT, f"archive_N{N}_{algo}{PART}.json"), "w") as f:
        json.dump({f"{k[0]},{k[1]}": dict(fitness=v[0], size=v[2], blocks=v[1].blocks, subst=v[1].subst,
                                          counter=v[1].counter, aggregate=v[1].aggregate)
                   for k, v in arch.cells.items()}, f, indent=1)

with open(os.path.join(ROOT, f"qd_results_N{N}{tag}{PART}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(os.path.join(ROOT, f"qd_traces_N{N}{tag}{PART}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(traces[0])); w.writeheader(); w.writerows(traces)
print("done")
