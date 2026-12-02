"""Evaluate the genotypes that the pooled exhaustive run left unfinished
(one worker was OOM-killed), one per subprocess with a memory cap and a
time limit; failures are recorded with status != ok and excluded from the
landscape, and their number is reported in the paper."""
import csv, json, os, subprocess, sys, time
D = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
SRC = os.path.join(os.path.dirname(__file__), "..", "src")
miss = json.load(open(os.path.join(D, "_missing_N7.json")))
OUT = os.path.join(D, "exhaustive_N7.csv")
FAIL = os.path.join(D, "exhaustive_N7_failed.csv")
fields = ["N", "blocks", "subst", "counter", "aggregate", "nu", "delta", "monomials",
          "coef_bits", "pred_nu", "pred_delta", "witness_ok", "seconds"]
code = r'''
import sys, json, time, resource
resource.setrlimit(resource.RLIMIT_AS, (2_500_000_000, 2_500_000_000))
sys.path.insert(0, %r)
from antidio.encoding import Genotype, evaluate, witness, predict
g = Genotype(**json.loads(sys.argv[1]))
t = time.time()
nu, delta, mono, bits = evaluate(g, 10)
ok = int(all(v == 0 for v in witness(g, 10)))
pn, pd = predict(g)
print(json.dumps(dict(nu=nu, delta=delta, monomials=mono, coef_bits=bits, pred_nu=pn, pred_delta=pd,
                      witness_ok=ok, seconds=round(time.time()-t, 3))))
''' % SRC
with open(OUT, "a", newline="") as f, open(FAIL, "w", newline="") as ff:
    w = csv.DictWriter(f, fieldnames=fields)
    wf = csv.DictWriter(ff, fieldnames=["blocks", "subst", "counter", "aggregate", "pred_delta", "status"])
    wf.writeheader()
    for i, gd in enumerate(miss):
        try:
            p = subprocess.run([sys.executable, "-c", code, json.dumps(gd)], capture_output=True, text=True, timeout=180)
            if p.returncode == 0:
                r = json.loads(p.stdout.strip().splitlines()[-1])
                w.writerow(dict(N=gd["N"], blocks="-".join(map(str, gd["blocks"])), subst="".join(map(str, gd["subst"])),
                                counter=gd["counter"], aggregate=gd["aggregate"], **r))
                status = "ok"
            else:
                status = "memory" if "MemoryError" in p.stderr or p.returncode < 0 else "error"
        except subprocess.TimeoutExpired:
            status = "timeout"
        print(i, gd["blocks"], gd["subst"], gd["counter"], gd["aggregate"], status, flush=True)
        if status != "ok":
            wf.writerow(dict(blocks="-".join(map(str, gd["blocks"])), subst="".join(map(str, gd["subst"])),
                             counter=gd["counter"], aggregate=gd["aggregate"], pred_delta="", status=status))
        f.flush(); ff.flush()
print("done")
