"""MAP-Elites, random search and greedy hill climbing over encoding genotypes.

Behaviour descriptor: (nu, delta).  Fitness: -log10(monomials).
Every algorithm is charged one unit of budget per *distinct* genotype whose
size is computed symbolically; the closed-form feasibility filter is free.
A process-wide cache (JSON on disk) stores computed sizes so that repeated
genotypes across seeds and algorithms are not recomputed.
"""
from __future__ import annotations
import json, math, os
from typing import Dict, Optional, Tuple
import numpy as np
from .encoding import Genotype, predict, evaluate, random_genotype, mutate, MAX_DELTA

LOG_MREF = 5.0      # reference log10(monomials) for QD-score (all observed sizes are below 10^5)


class Cache:
    def __init__(self, path: str):
        self.path = path
        self.d: Dict[str, Optional[Tuple[int, int, int, int]]] = {}
        if os.path.exists(path):
            self.d = {k: (tuple(v) if v is not None else None) for k, v in json.load(open(path)).items()}

    @staticmethod
    def key(g: Genotype) -> str:
        return json.dumps(g.key())

    def get(self, g):
        return self.d.get(self.key(g))

    def put(self, g, size):
        self.d[self.key(g)] = tuple(size)

    def save(self):
        json.dump(self.d, open(self.path, "w"))


class Evaluator:
    def __init__(self, cache: Cache, h0: int, surrogate=None, cache_only: bool = False):
        self.cache, self.h0, self.surrogate = cache, h0, surrogate
        self.cache_only = cache_only
        self.failed = 0
        self.proposals = 0          # feasible candidates handed to the evaluator (repeated or not)
        self.repeated = 0           # candidates already seen in this run
        self.evaluations = 0
        self.seen = set()

    def feasible(self, g):
        if predict(g)[1] > MAX_DELTA:
            return False
        k = Cache.key(g)
        if k in self.cache.d and self.cache.d[k] is None:
            return False                      # expansion exceeded memory/time earlier
        if self.cache_only and k not in self.cache.d:
            return False
        return True

    def __call__(self, g):
        k = Cache.key(g)
        self.proposals += 1
        if k not in self.seen:
            self.seen.add(k)
            self.evaluations += 1
        else:
            self.repeated += 1
        s = self.cache.get(g)
        if s is None:
            try:
                s = evaluate(g, self.h0)
            except (MemoryError, RecursionError, OverflowError):
                self.cache.d[k] = None
                self.failed += 1
                return None
            self.cache.put(g, s)
        return s


def fitness(size):
    return -math.log10(size[2])


class Archive:
    def __init__(self):
        self.cells: Dict[Tuple[int, int], Tuple[float, Genotype, Tuple]] = {}

    def add(self, g, size):
        cell = (size[0], size[1])
        f = fitness(size)
        if cell not in self.cells or f > self.cells[cell][0]:
            self.cells[cell] = (f, g, size)
            return True
        return False

    def metrics(self):
        if not self.cells:
            return dict(qd_score=0.0, coverage=0, max_fitness=float("-inf"), min_monomials=None)
        fs = [v[0] for v in self.cells.values()]
        return dict(qd_score=sum(LOG_MREF + f for f in fs), coverage=len(self.cells),
                    max_fitness=max(fs), min_monomials=min(v[2][2] for v in self.cells.values()))

    def random_elite(self, rng):
        keys = list(self.cells)
        return self.cells[keys[int(rng.integers(0, len(keys)))]][1]


def _propose(gen, ev, rng, n_cand):
    """Return a feasible candidate; with a surrogate, best predicted of n_cand."""
    cands = []
    for _ in range(50 * n_cand):
        g = gen()
        if ev.feasible(g):
            cands.append(g)
            if len(cands) >= n_cand:
                break
    if not cands:
        return None
    if ev.surrogate is None or len(cands) == 1:
        return cands[0]
    pred = ev.surrogate(cands)
    return cands[int(np.argmax(pred))]


def run(algorithm: str, N: int, ev: Evaluator, budget: int, seed: int,
        n_init: int = 20, batch: int = 10, n_cand: int = 1, trace_every: int = 10,
        accounting: str = "genotype"):
    """accounting: 'genotype' charges one unit per distinct genotype expanded;
    'proposal' charges one unit per feasible candidate handed to the evaluator."""
    rng = np.random.default_rng(seed)
    arch = Archive()
    trace = []
    best = None
    stall = 0          # proposals since the last new evaluation
    ev.restarts = 0
    restart = False
    spent = lambda: ev.evaluations if accounting == "genotype" else ev.proposals
    while spent() < budget:
        before = ev.evaluations
        if stall > 100:
            ev.restarts += 1
            stall = 0
            restart = True
        if algorithm == "random" or len(arch.cells) < n_init or restart:
            g = _propose(lambda: random_genotype(N, rng), ev, rng, n_cand)
            restart = False
        elif algorithm == "mapelites":
            parent = arch.random_elite(rng)
            g = _propose(lambda: mutate(parent, rng), ev, rng, n_cand)
        elif algorithm == "greedy":
            parent = best[1]
            g = _propose(lambda: mutate(parent, rng), ev, rng, n_cand)
        else:
            raise ValueError(algorithm)
        if g is None:
            stall += 1
            continue
        size = ev(g)
        stall = 0 if ev.evaluations > before else stall + 1
        if size is None:
            continue
        arch.add(g, size)
        f = fitness(size)
        if best is None or f > best[0]:
            best = (f, g)
        if spent() % trace_every == 0:
            trace.append((spent(), arch.metrics()))
    return arch, trace
