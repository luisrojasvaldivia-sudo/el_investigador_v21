# antihydra-diophantine

Block and exponential-Diophantine encodings of the halting problem of **Antihydra**
(a six-state Busy Beaver candidate whose halting is open), with exact size
measurement (unknowns ν, degree δ, monomials, coefficient bits) and
quality-diversity illumination of the ν–δ trade-off with MAP-Elites.

Authors: Luis Rojas-Valdivia and José García, Escuela de Ingeniería de
Construcción y Transporte, Pontificia Universidad Católica de Valparaíso.

## What is here

| path | content |
|---|---|
| `src/antidio/antihydra.py` | the high-level rule `h -> h + h//2` with the counter, the hydra family |
| `src/antidio/encoding.py` | bounded-horizon block encoding, closed-form size, witness check, mutations |
| `src/antidio/expdio.py` | horizon-free exponential-Diophantine encoding (9 unknowns, 2 exponentials, 2 binomials) and its numeric check |
| `src/antidio/qd.py` | MAP-Elites, random search, greedy hill climbing, archive metrics |
| `src/antidio/surrogate.py` | MLP surrogate on genotype features |
| `experiments/exp1_*.py` … `exp5_*.py` | the experiments, each writing CSV/JSON to `data/processed/` |
| `data/processed/*.csv` | all results used in the paper |
| `tests/` | pytest suite (rule, interpolants, closed-form size, witnesses) |
| `paper/` | LaTeX sources of the article |

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q tests
bash scripts/run_all.sh        # ~2-3 h on 2 cores
```

Every encoding whose size is reported was checked on a hydra instance that
halts at the same horizon: the witness built from its trajectory makes every
equation vanish (`witness_ok` column). Nothing here is a formal proof; the
Isabelle/HOL certification is future work.

## Rule

From the bbchallenge wiki: start with `h = 8`, `c = 0`; if `h` is even `c += 2`
else `c -= 1`; then `h += h // 2`; the machine halts iff `c` reaches `-1`.
With `h = 2q + r`, the step is `h' = 3q + r` and halting at step N means
`2N - 3*(number of odd values) + 1 = 0`.
