"""Bounded-horizon Diophantine encodings of hydra halting and their size.

The N steps of the hydra iteration are cut into blocks of m in {1,2,3,4}
consecutive steps.  Inside a block the value h = 2^m p + e (0 <= e < 2^m)
evolves as h_{+m} = 3^m p + F_m(e) and contributes G_m(e) odd values, where
F_m, G_m are the integer-valued interpolation polynomials of the residue
dynamics e -> e + floor(e/2) on {0,...,2^m-1}.  Each block costs one
unknown p and one degree-2^m constraint prod_{v<2^m}(h - 2^m p - v) = 0.
The next value h_{+m} may be a fresh unknown (linear equation, +1 unknown)
or be substituted as an expression (no unknown, degree composes).

A genotype = (N, block sizes, substitute flags, counter style, aggregate).
All unknowns are natural numbers.  Size = (nu, delta, monomials, coef bits).
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Tuple
import sympy as sp

E = sp.Symbol("e")


@lru_cache(maxsize=None)
def block_polys(m: int):
    """Return (L, LF, LG): integer polynomials L*F_m, L*G_m in E and scale L."""
    pts_F, pts_G = [], []
    for e in range(2 ** m):
        x, odd = e, 0
        for _ in range(m):
            odd += x & 1
            x = x + (x >> 1)
        pts_F.append((e, x))
        pts_G.append((e, odd))
    F = sp.interpolate(pts_F, E) if m > 0 else sp.Integer(0)
    G = sp.interpolate(pts_G, E)
    F, G = sp.expand(F), sp.expand(G)
    den = sp.ilcm(*[sp.Rational(c).q for c in sp.Poly(F, E).coeffs() + sp.Poly(G, E).coeffs()])
    L = int(den)
    return L, sp.expand(L * F), sp.expand(L * G)


@dataclass
class Genotype:
    N: int
    blocks: List[int]        # sizes, sum == N, each in 1..4
    subst: List[int]         # per block: 1 = substitute h_next, 0 = fresh unknown
    counter: str = "sum"     # "sum" or "running"
    aggregate: int = 0

    def key(self):
        return (self.N, tuple(self.blocks), tuple(self.subst), self.counter, self.aggregate)


def default_genotype(N: int) -> Genotype:
    return Genotype(N, [1] * N, [0] * N, "sum", 0)


def build_system(g: Genotype, h0: int = 8):
    assert sum(g.blocks) == g.N and all(1 <= m <= 4 for m in g.blocks)
    eqs, unknowns = [], []
    h = sp.Integer(h0)
    odd_terms = []          # (L, LG(e)) pairs; odd count = sum G
    # we keep the odd count exact by storing rational G and scaling once at the end
    odd_sum = sp.Integer(0)
    for b, (m, s) in enumerate(zip(g.blocks, g.subst)):
        p = sp.Symbol(f"p{b}", integer=True, nonnegative=True)
        unknowns.append(p)
        e = h - 2 ** m * p
        eqs.append(sp.Mul(*[(e - v) for v in range(2 ** m)]))     # residue in range
        L, LF, LG = block_polys(m)
        Fe = LF.subs(E, e) / L
        Ge = LG.subs(E, e) / L
        odd_sum += Ge
        hnext = 3 ** m * p + Fe
        if s or b == len(g.blocks) - 1:
            h = hnext                                   # expression (last h never needed)
        else:
            hn = sp.Symbol(f"h{b+1}", integer=True, nonnegative=True)
            unknowns.append(hn)
            eqs.append(sp.together(hn - hnext))
            h = hn
    N = g.N
    if g.counter == "sum":
        eqs.append(2 * N - 3 * odd_sum + 1)
    else:
        prev = sp.Integer(0)
        # running counters per block: s_b = s_{b-1} + 3 m_b - 3 G_b >= 0 always
        acc = sp.Integer(0)
        for b, m in enumerate(g.blocks):
            sb = sp.Symbol(f"s{b+1}", integer=True, nonnegative=True)
            unknowns.append(sb)
            L, LF, LG = block_polys(m)
            # recompute G_b for this block from stored odd_sum pieces is awkward;
            # instead track incrementally below
        # rebuild incrementally (cheap)
        unknowns = [u for u in unknowns if not str(u).startswith("s")]
        h = sp.Integer(h0)
        prev = sp.Integer(0)
        for b, (m, s) in enumerate(zip(g.blocks, g.subst)):
            p = sp.Symbol(f"p{b}", integer=True, nonnegative=True)
            e = h - 2 ** m * p
            L, LF, LG = block_polys(m)
            Ge = LG.subs(E, e) / L
            sb = sp.Symbol(f"s{b+1}", integer=True, nonnegative=True)
            unknowns.append(sb)
            eqs.append(sb - prev - 3 * m + 3 * Ge)
            prev = sb
            hnext = 3 ** m * p + LF.subs(E, e) / L
            h = hnext if (s or b == len(g.blocks) - 1) else sp.Symbol(f"h{b+1}", integer=True, nonnegative=True)
        eqs.append(prev - (N - 1))
    # clear denominators so every equation is an integer polynomial
    clean = []
    for eq in eqs:
        num, den = sp.fraction(sp.together(sp.expand(eq)))
        clean.append(sp.expand(num))
    return clean, unknowns


def size_of(eqs, unknowns, aggregate: int):
    if aggregate:
        polys = [sp.Poly(sp.expand(sum(e ** 2 for e in eqs)), *unknowns)]
    else:
        polys = [sp.Poly(e, *unknowns) for e in eqs]
    nu = len(unknowns)
    delta = max(p.total_degree() for p in polys)
    monos = sum(len(p.terms()) for p in polys)
    coef_bits = max(abs(int(c)).bit_length() for p in polys for c in p.coeffs())
    return nu, delta, monos, coef_bits


def evaluate(g: Genotype, h0: int = 8):
    eqs, unknowns = build_system(g, h0)
    return size_of(eqs, unknowns, g.aggregate)


def witness(g: Genotype, h0: int):
    """Natural-number witness built from the trajectory; returns the list of
    residuals (all must be 0 when the instance halts at exactly N = g.N)."""
    from .antihydra import trajectory
    eqs, unknowns = build_system(g, h0)
    hs, qs, rs = trajectory(h0, g.N)
    sub, k, prev = {}, 0, 0
    for b, m in enumerate(g.blocks):
        hk = hs[k]
        sub[sp.Symbol(f"p{b}", integer=True, nonnegative=True)] = hk // 2 ** m
        k += m
        sub[sp.Symbol(f"h{b+1}", integer=True, nonnegative=True)] = hs[k]
        prev += 3 * m - 3 * sum(rs[k - m:k])
        sub[sp.Symbol(f"s{b+1}", integer=True, nonnegative=True)] = prev
    return [int(e.subs(sub)) for e in eqs]


def random_genotype(N: int, rng) -> Genotype:
    blocks, left = [], N
    while left > 0:
        m = int(rng.integers(1, min(4, left) + 1))
        blocks.append(m)
        left -= m
    subst = [int(rng.integers(0, 2)) for _ in blocks]
    return Genotype(N, blocks, subst, "sum" if rng.random() < 0.7 else "running", int(rng.integers(0, 2)))


def mutate(g: Genotype, rng) -> Genotype:
    blocks, subst = list(g.blocks), list(g.subst)
    op = rng.integers(0, 5)
    if op == 0 and len(blocks) > 1:                       # merge two adjacent blocks
        i = int(rng.integers(0, len(blocks) - 1))
        if blocks[i] + blocks[i + 1] <= 4:
            blocks[i] += blocks[i + 1]; del blocks[i + 1]; del subst[i + 1]
    elif op == 1:                                           # split a block
        i = int(rng.integers(0, len(blocks)))
        if blocks[i] > 1:
            a = int(rng.integers(1, blocks[i]))
            blocks[i:i + 1] = [a, blocks[i] - a]; subst[i:i + 1] = [subst[i], int(rng.integers(0, 2))]
    elif op == 2:                                           # flip substitution flag
        i = int(rng.integers(0, len(subst))); subst[i] ^= 1
    counter = g.counter if op != 3 else ("running" if g.counter == "sum" else "sum")
    aggregate = g.aggregate if op != 4 else g.aggregate ^ 1
    return Genotype(g.N, blocks, subst, counter, aggregate)


def predict(g: Genotype):
    """Closed-form (nu, delta) prediction without expansion; used as a
    feasibility filter and as a sanity check of the symbolic computation."""
    nb = len(g.blocks)
    nu = nb + sum(1 for b, s in enumerate(g.subst) if (not s) and b < nb - 1)
    if g.counter == "running":
        nu += nb
    d_h, delta = 0, 1
    for b, (m, s) in enumerate(zip(g.blocks, g.subst)):
        d_e = max(d_h, 1)
        delta = max(delta, 2 ** m * d_e)
        d_F = (2 ** m - 1) * d_e if m > 1 else d_e
        delta = max(delta, d_F)                     # counter / linking equation
        d_h = d_F if (s or b == nb - 1) else 1
    if g.aggregate:
        delta *= 2
    return nu, delta


import os
MAX_DELTA = int(os.environ.get("ANTIDIO_MAX_DELTA", "16"))


def evaluate_safe(g: Genotype, h0: int = 8):
    nu, delta = predict(g)
    if delta > MAX_DELTA:
        return None
    return evaluate(g, h0)
