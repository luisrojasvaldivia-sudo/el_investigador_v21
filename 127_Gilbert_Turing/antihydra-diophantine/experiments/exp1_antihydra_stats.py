"""Antihydra trajectory statistics and the hydra family halting table."""
import csv, os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from antidio.antihydra import simulate, hydra_family
from antidio.expdio import witness

ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MAX = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000

# trajectory of the counter, sampled
h, c, odd = 8, 0, 0
rows = []
checkpoints = {int(10 ** (k / 4)) for k in range(0, 25)}
cmin = 0
for n in range(1, MAX + 1):
    if h & 1:
        c -= 1; odd += 1
    else:
        c += 2
    h += h >> 1
    cmin = min(cmin, c)
    if n in checkpoints or n == MAX:
        rows.append(dict(N=n, c=c, c_min=cmin, odd=odd, odd_frac=odd / n, h_bits=h.bit_length(),
                         counter_residual=2 * n - 3 * odd + 1))
with open(os.path.join(ROOT, "antihydra_trajectory.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
json.dump(dict(max_steps=MAX, c_final=c, c_min=cmin, odd=odd, h_bits=h.bit_length()),
          open(os.path.join(ROOT, "antihydra_summary.json"), "w"), indent=1)

# hydra family
fam = hydra_family(3000, 2000)
with open(os.path.join(ROOT, "hydra_family.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["h0", "halted", "steps", "odd_count", "c_min", "expdio_sound"])
    w.writeheader()
    for r in fam:
        ok = ""
        if r.halted and r.steps <= 80:
            wv = witness(r.h0, r.steps)
            ok = int(all(v == 0 for k, v in wv.items() if k in ("X1_B", "X2_BN", "D1", "D2", "C1_mod", "C2"))
                     and wv["M1_lucas"] and wv["M2_lucas"])
        w.writerow(dict(h0=r.h0, halted=int(r.halted), steps=r.steps if r.halted else "",
                        odd_count=r.odd_count, c_min=r.c_min, expdio_sound=ok))
print("done", c, cmin, odd)
