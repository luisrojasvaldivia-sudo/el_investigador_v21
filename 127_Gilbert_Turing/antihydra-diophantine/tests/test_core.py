import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from antidio.antihydra import simulate, trajectory
from antidio.encoding import (Genotype, default_genotype, predict, evaluate, witness,
                              random_genotype, mutate, block_polys, MAX_DELTA)
from antidio.expdio import witness as expdio_witness


def test_rule_matches_wiki_first_values():
    hs, _, _ = trajectory(8, 5)
    assert hs == [8, 12, 18, 27, 40, 60]


def test_halting_times_are_1_mod_3():
    for h0 in range(1, 300):
        r = simulate(h0, 500)
        if r.halted:
            assert r.steps % 3 == 1 and 2 * r.steps - 3 * r.odd_count + 1 == 0


def test_antihydra_does_not_halt_early():
    r = simulate(8, 20000)
    assert not r.halted and r.c_min == 0


def test_block_polys_interpolate():
    for m in range(1, 5):
        L, LF, LG = block_polys(m)
        for e in range(2 ** m):
            x, odd = e, 0
            for _ in range(m):
                odd += x & 1
                x = x + (x >> 1)
            assert int(LF.subs("e", e)) == L * x and int(LG.subs("e", e)) == L * odd


def test_prediction_matches_expansion():
    rng = np.random.default_rng(3)
    n = 0
    while n < 15:
        g = random_genotype(5, rng)
        if predict(g)[1] > 8:
            continue
        s = evaluate(g, 6)
        assert (s[0], s[1]) == predict(g)
        n += 1


def test_witness_vanishes_on_halting_instances():
    rng = np.random.default_rng(5)
    for N, h0 in [(1, 1), (4, 6), (7, 10)]:
        assert all(v == 0 for v in witness(default_genotype(N), h0))
        for _ in range(5):
            g = random_genotype(N, rng)
            if predict(g)[1] <= MAX_DELTA:
                assert all(v == 0 for v in witness(g, h0))


def test_witness_fails_on_wrong_horizon():
    # h0=10 halts at N=7, so the N=4 system must not be satisfied by its prefix
    assert any(v != 0 for v in witness(default_genotype(4), 10))


def test_mutation_keeps_invariants():
    rng = np.random.default_rng(7)
    g = default_genotype(8)
    for _ in range(200):
        g = mutate(g, rng)
        assert sum(g.blocks) == 8 and all(1 <= m <= 4 for m in g.blocks) and len(g.subst) == len(g.blocks)


def test_expdio_witness():
    for h0, N in [(1, 1), (6, 4), (10, 7), (30, 10)]:
        w = expdio_witness(h0, N, use_comb=(N == 1))
        assert all(w[k] == 0 for k in ("X1_B", "X2_BN", "D1", "D2", "C1_mod", "C2"))
        assert w["M1_lucas"] and w["M2_lucas"]
