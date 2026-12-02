"""Seed the N=7 evaluation cache from the exhaustive CSV so that the N=7
searches are charged for evaluations without recomputing them."""
import csv, json, os
D = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
rows = csv.DictReader(open(os.path.join(D, "exhaustive_N7.csv")))
cache = {}
for r in rows:
    key = json.dumps([7, [int(x) for x in r["blocks"].split("-")], [int(c) for c in r["subst"]], r["counter"], int(r["aggregate"])])
    cache[key] = [int(r["nu"]), int(r["delta"]), int(r["monomials"]), int(r["coef_bits"])]
json.dump(cache, open(os.path.join(D, "cache_N7.json"), "w"))
print(len(cache))
