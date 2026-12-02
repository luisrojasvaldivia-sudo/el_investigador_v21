"""Tables for v3: both budget accountings, Holm-adjusted p-values, proposal /
repeat / restart counts, and exact Pareto-front recovery at N=7."""
import csv, json, os, sys
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
D = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
T = os.path.join(os.path.dirname(__file__), "..", "paper", "tables")

def holm(ps):
    ps = np.array(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, idx in enumerate(o):
        run = max(run, (m - i) * ps[idx]); adj[idx] = min(run, 1)
    return adj

# exact Pareto front at N=7
ex = list(csv.DictReader(open(os.path.join(D, "exhaustive_N7.csv")))); cells = {}
for r in ex:
    k = (int(r["nu"]), int(r["delta"])); cells[k] = min(int(r["monomials"]), cells.get(k, 10 ** 9))
pts = sorted((k[0], k[1], v) for k, v in cells.items())
PARETO = [p for p in pts if not any(q[0] <= p[0] and q[1] <= p[1] and q[2] <= p[2] and q != p for q in pts)]

def pareto_recovery(N, accounting, budget, seeds):
    from antidio.qd import Cache, Evaluator, run
    cache = Cache(os.path.join(D, f"cache_N{N}.json")); out = {}
    for a in ["mapelites", "random", "greedy"]:
        got = []
        for seed in range(seeds):
            ev = Evaluator(cache, 10, cache_only=True); arch, _ = run(a, N, ev, budget, seed, accounting=accounting)
            got.append(sum(1 for (nu, de, m) in PARETO if (nu, de) in arch.cells and arch.cells[(nu, de)][2][2] == m))
        out[a] = np.array(got, float)
    return out

summary = {}
for N, tag, seeds, budget in [(7, "", 30, 120), (7, "_prop", 30, 120), (10, "", 20, 80), (10, "_prop", 20, 80)]:
    rows = list(csv.DictReader(open(os.path.join(D, f"qd_results_N{N}{tag}.csv"))))
    algos = ["mapelites", "random", "greedy"]
    g = lambda a, k: np.array([float(x[k]) for x in sorted([x for x in rows if x["algorithm"] == a], key=lambda x: int(x["seed"]))])
    metrics = ["qd_score", "coverage", "min_monomials"]
    par = pareto_recovery(7, "genotype" if tag == "" else "proposal", budget, seeds) if N == 7 else None
    if par: metrics.append("pareto")
    data = {a: {k: (g(a, k) if k != "pareto" else par[a]) for k in metrics} for a in algos}
    ps, keys = [], []
    for b in ["random", "greedy"]:
        for k in metrics:
            x, y = data["mapelites"][k], data[b][k]
            ps.append(wilcoxon(x, y).pvalue if np.any(x != y) else 1.0); keys.append((b, k))
    adj = dict(zip(keys, holm(ps)))
    acc = "genotype" if tag == "" else "proposal"
    summary[f"N{N}_{acc}"] = {a: {k: dict(median=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75))) for k, v in data[a].items()} | dict(
        proposals=float(np.mean(g(a, "proposals"))), repeated=float(np.mean(g(a, "repeated"))), restarts=float(np.mean(g(a, "restarts"))), evaluations=float(np.mean(g(a, "evaluations")))) for a in algos}
    summary[f"N{N}_{acc}"]["holm"] = {f"{b}:{k}": float(v) for (b, k), v in adj.items()}
    head = {"qd_score": "QD-score", "coverage": "coverage", "min_monomials": "best monomials", "pareto": "Pareto points"}
    with open(os.path.join(T, f"tab_qd_N{N}{tag}_v3.tex"), "w") as f:
        f.write("\\begin{tabular}{l" + "c" * len(metrics) + "}\\toprule\nsearcher & " + " & ".join(head[k] for k in metrics) + "\\\\\\midrule\n")
        for a in algos:
            cells_ = []
            for k in metrics:
                v = data[a][k]; s = f"{np.median(v):.1f} [{np.percentile(v,25):.0f}, {np.percentile(v,75):.0f}]"
                if a != "mapelites":
                    p = adj[(a, k)]; s += " (" + (f"$p={p:.2g}$" if p >= 1e-4 else "$p<10^{-4}$") + ")"
                cells_.append(s)
            f.write(f"{ {'mapelites':'MAP-Elites','random':'random','greedy':'greedy'}[a] } & " + " & ".join(cells_) + "\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
with open(os.path.join(T, "tab_counts_v3.tex"), "w") as f:
    f.write("\\begin{tabular}{llcccc}\\toprule\nhorizon & accounting & searcher & proposals & repeated & restarts\\\\\\midrule\n")
    for key in ["N7_genotype", "N7_proposal", "N10_genotype", "N10_proposal"]:
        Nn, acc = key.split("_")
        for a in ["mapelites", "random", "greedy"]:
            d = summary[key][a]
            f.write(f"{Nn[1:]} & {acc} & { {'mapelites':'MAP-Elites','random':'random','greedy':'greedy'}[a] } & {d['proposals']:.0f} & {d['repeated']:.0f} & {d['restarts']:.1f}\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
json.dump(dict(pareto=PARETO, summary=summary), open(os.path.join(D, "qd_summary_v3.json"), "w"), indent=1)
print(json.dumps(summary, indent=1)[:3000])
