"""Figures, tables and statistics from the CSV outputs of experiments 1-4."""
import csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ROOT = os.path.join(os.path.dirname(__file__), "..")
D = os.path.join(ROOT, "data", "processed")
F = os.path.join(ROOT, "figures")
T = os.path.join(ROOT, "paper", "tables")
os.makedirs(F, exist_ok=True); os.makedirs(T, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 150})
stats = {}

# ---------- Fig 1: Antihydra counter trajectory ----------
rows = list(csv.DictReader(open(os.path.join(D, "antihydra_trajectory.csv"))))
n = np.array([int(r["N"]) for r in rows]); c = np.array([int(r["c"]) for r in rows])
of = np.array([float(r["odd_frac"]) for r in rows]); hb = np.array([int(r["h_bits"]) for r in rows])
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
ax[0].loglog(n, c, "o-", ms=3, label="$c_N$"); ax[0].loglog(n, n / 2, "--", lw=1, label="$N/2$")
ax[0].set_xlabel("rule steps $N$"); ax[0].set_ylabel("counter"); ax[0].legend()
ax[1].semilogx(n, of, "o-", ms=3); ax[1].axhline(0.5, ls="--", lw=1, color="gray")
ax[1].set_xlabel("rule steps $N$"); ax[1].set_ylabel("fraction of odd values $O_N/N$")
ax[1].set_ylim(0.3, 0.7)
fig.tight_layout(); fig.savefig(os.path.join(F, "fig1_antihydra_counter.pdf")); plt.close(fig)
summ = json.load(open(os.path.join(D, "antihydra_summary.json")))
stats["antihydra"] = summ

# ---------- hydra family ----------
fam = list(csv.DictReader(open(os.path.join(D, "hydra_family.csv"))))
halted = [r for r in fam if r["halted"] == "1"]
stats["hydra_family"] = dict(n=len(fam), halted=len(halted),
                             expdio_checked=sum(1 for r in fam if r["expdio_sound"] == "1"),
                             expdio_failed=sum(1 for r in fam if r["expdio_sound"] == "0"),
                             max_halting_time=max(int(r["steps"]) for r in halted))

# ---------- Fig 2: exhaustive N=7 landscape ----------
ex = list(csv.DictReader(open(os.path.join(D, "exhaustive_N7.csv"))))
stats["exhaustive_N7"] = dict(n=len(ex), witness_ok=sum(int(r["witness_ok"]) for r in ex),
                              pred_mismatch=sum(1 for r in ex if (r["nu"], r["delta"]) != (r["pred_nu"], r["pred_delta"])),
                              seconds=sum(float(r["seconds"]) for r in ex))
best = {}
for r in ex:
    cell = (int(r["nu"]), int(r["delta"])); m = int(r["monomials"])
    if cell not in best or m < best[cell][0]:
        best[cell] = (m, r)
stats["exhaustive_N7"]["cells"] = len(best)
nus = sorted({k[0] for k in best}); des = sorted({k[1] for k in best})
grid = np.full((len(des), len(nus)), np.nan)
for (nu, de), (m, _) in best.items():
    grid[des.index(de), nus.index(nu)] = np.log10(m)
fig, ax = plt.subplots(figsize=(5.2, 3.2))
im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
ax.set_xticks(range(len(nus))); ax.set_xticklabels(nus); ax.set_yticks(range(len(des))); ax.set_yticklabels(des)
ax.set_xlabel(r"unknowns $\nu$"); ax.set_ylabel(r"degree $\delta$")
for (nu, de), (m, _) in best.items():
    ax.text(nus.index(nu), des.index(de), str(m), ha="center", va="center", fontsize=5.5, color="w")
plt.colorbar(im, ax=ax, label=r"$\log_{10}$ monomials (best in cell)")
fig.tight_layout(); fig.savefig(os.path.join(F, "fig2_landscape_N7.pdf")); plt.close(fig)

# Pareto front (nu, delta, monomials) minimal
pts = sorted((k[0], k[1], v[0]) for k, v in best.items())
pareto = [p for p in pts if not any((q[0] <= p[0] and q[1] <= p[1] and q[2] <= p[2] and q != p) for q in pts)]
stats["exhaustive_N7"]["pareto"] = pareto
with open(os.path.join(T, "tab_pareto_N7.tex"), "w") as f:
    f.write("\\begin{tabular}{rrrrll}\\toprule\n$\\nu$ & $\\delta$ & monomials & coef.\\ bits & blocks & flags\\\\\\midrule\n")
    for nu, de, m in pareto:
        r = best[(nu, de)][1]
        f.write(f"{nu} & {de} & {m} & {r['coef_bits']} & {r['blocks']} & {r['subst']}/{r['counter']}/{'agg' if r['aggregate']=='1' else 'sys'}\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")

# ---------- Fig 3 / Table: QD comparison ----------
def qd_table(N, tag=""):
    p = os.path.join(D, f"qd_results_N{N}{tag}.csv")
    if not os.path.exists(p):
        return None
    rr = list(csv.DictReader(open(p)))
    algos = sorted({r["algorithm"] for r in rr}, key=lambda a: (a != "mapelites", a))
    out = {}
    for a in algos:
        sub = sorted([r for r in rr if r["algorithm"] == a], key=lambda r: int(r["seed"]))
        out[a] = {k: np.array([float(r[k]) for r in sub]) for k in ("qd_score", "coverage", "max_fitness", "min_monomials")}
    ref = algos[0]
    lines = []
    for a in algos:
        row = [a]
        for k in ("qd_score", "coverage", "min_monomials"):
            x = out[a][k]; row.append(f"{np.median(x):.1f} [{np.percentile(x,25):.1f}, {np.percentile(x,75):.1f}]")
            if a != ref:
                y = out[ref][k]
                try:
                    pv = wilcoxon(y, x).pvalue
                except ValueError:
                    pv = 1.0
                better = np.mean(y < x) if k == "min_monomials" else np.mean(y > x)
                row[-1] += f" ($p={pv:.2g}$, {better:.2f})"
        lines.append(" & ".join(row) + "\\\\")
    with open(os.path.join(T, f"tab_qd_N{N}{tag}.tex"), "w") as f:
        f.write("\\begin{tabular}{lp{3.6cm}p{3.6cm}p{3.6cm}}\\toprule\nalgorithm & QD-score & coverage (cells) & best monomials\\\\\\midrule\n")
        f.write("\n".join(lines) + "\n\\bottomrule\\end{tabular}\n")
    return {a: {k: dict(median=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)))
                for k, v in out[a].items()} for a in algos}

for N in (7, 10):
    r = qd_table(N)
    if r: stats[f"qd_N{N}"] = r
    r = qd_table(N, "_surr")
    if r: stats[f"qd_N{N}_surr"] = r
    tp = os.path.join(D, f"qd_traces_N{N}.csv")
    if os.path.exists(tp):
        tr = list(csv.DictReader(open(tp)))
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
        for a, col in zip(["mapelites", "random", "greedy"], ["C0", "C1", "C2"]):
            sub = [t for t in tr if t["algorithm"] == a]
            evs = sorted({int(t["evaluations"]) for t in sub})
            for j, key in enumerate(["qd_score", "coverage"]):
                med = [np.median([float(t[key]) for t in sub if int(t["evaluations"]) == e]) for e in evs]
                lo = [np.percentile([float(t[key]) for t in sub if int(t["evaluations"]) == e], 25) for e in evs]
                hi = [np.percentile([float(t[key]) for t in sub if int(t["evaluations"]) == e], 75) for e in evs]
                ax[j].plot(evs, med, color=col, label=a); ax[j].fill_between(evs, lo, hi, color=col, alpha=0.2)
        ax[0].set_ylabel("QD-score"); ax[1].set_ylabel("coverage (cells)")
        for a_ in ax: a_.set_xlabel("evaluations")
        ax[0].legend(fontsize=7)
        nseeds = len({t["seed"] for t in tr}); fig.suptitle(f"N = {N}, {nseeds} seeds, median and IQR", fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(F, f"fig3_qd_traces_N{N}.pdf")); plt.close(fig)

# ---------- Fig 4: archive at N=10 (MAP-Elites, last seed) ----------
ap = os.path.join(D, "archive_N10_mapelites.json")
if os.path.exists(ap):
    arch = json.load(open(ap))
    cells = {tuple(int(x) for x in k.split(",")): v for k, v in arch.items()}
    nus = sorted({k[0] for k in cells}); des = sorted({k[1] for k in cells})
    grid = np.full((len(des), len(nus)), np.nan)
    for (nu, de), v in cells.items():
        grid[des.index(de), nus.index(nu)] = np.log10(v["size"][2])
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(nus))); ax.set_xticklabels(nus); ax.set_yticks(range(len(des))); ax.set_yticklabels(des)
    ax.set_xlabel(r"unknowns $\nu$"); ax.set_ylabel(r"degree $\delta$")
    for (nu, de), v in cells.items():
        ax.text(nus.index(nu), des.index(de), str(v["size"][2]), ha="center", va="center", fontsize=5.5, color="w")
    plt.colorbar(im, ax=ax, label=r"$\log_{10}$ monomials (elite)")
    fig.tight_layout(); fig.savefig(os.path.join(F, "fig4_archive_N10.pdf")); plt.close(fig)
    pts = sorted((k[0], k[1], v["size"][2]) for k, v in cells.items())
    stats["archive_N10_pareto"] = [p for p in pts if not any((q[0] <= p[0] and q[1] <= p[1] and q[2] <= p[2] and q != p) for q in pts)]

# ---------- surrogate ----------
sp_ = os.path.join(D, "surrogate_metrics.json")
if os.path.exists(sp_):
    stats["surrogate"] = json.load(open(sp_))

# ---------- size vs horizon for the default genotype and the best-nu genotype ----------
sys.path.insert(0, os.path.join(ROOT, "src"))
from antidio.encoding import Genotype, evaluate, default_genotype
hz = []
for N in (1, 4, 7, 10, 13, 16, 19, 22):
    d = evaluate(default_genotype(N), 8)
    d_agg = evaluate(Genotype(N, [1] * N, [0] * N, "sum", 1), 8)
    # all-substituted single-step blocks: nu = N, delta grows? (m=1 substitution keeps degree 1)
    s = evaluate(Genotype(N, [1] * N, [1] * N, "sum", 0), 8)
    s_agg = evaluate(Genotype(N, [1] * N, [1] * N, "sum", 1), 8)
    hz.append(dict(N=N, default=d, default_agg=d_agg, subst=s, subst_agg=s_agg))
stats["horizon_scaling"] = hz
with open(os.path.join(T, "tab_horizon.tex"), "w") as f:
    f.write("\\begin{tabular}{r cc cc}\\toprule\n & \\multicolumn{2}{c}{fresh unknowns ($s_b=0$)} & \\multicolumn{2}{c}{substituted ($s_b=1$)}\\\\\n$N$ & system $(\\nu,\\delta,\\#)$ & one polynomial & system $(\\nu,\\delta,\\#)$ & one polynomial\\\\\\midrule\n")
    for r in hz:
        f.write(f"{r['N']} & ({r['default'][0]}, {r['default'][1]}, {r['default'][2]}) & ({r['default_agg'][0]}, {r['default_agg'][1]}, {r['default_agg'][2]}) & ({r['subst'][0]}, {r['subst'][1]}, {r['subst'][2]}) & ({r['subst_agg'][0]}, {r['subst_agg'][1]}, {r['subst_agg'][2]})\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")

json.dump(stats, open(os.path.join(D, "stats_summary.json"), "w"), indent=1, default=str)
print(json.dumps(stats, indent=1, default=str)[:6000])
