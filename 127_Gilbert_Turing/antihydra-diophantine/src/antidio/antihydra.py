"""Antihydra high-level dynamics and the hydra family.

Rule (bbchallenge wiki, Antihydra): h_0 = 8, c_0 = 0.
At each step, if h is even then c += 2 else c -= 1; then h += h // 2.
The Turing machine halts iff c reaches -1.

Writing h_k = 2 q_k + r_k with r_k in {0,1}, the update is h_{k+1} = 3 q_k + r_k
and the counter after N steps is c_N = 2 E_N - O_N where O_N = sum r_k (k < N)
and E_N = N - O_N.  Because c moves by +2 or -1, the first time c < 0 it equals -1,
so halting <=> exists N with 2N - 3 O_N + 1 = 0.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Run:
    h0: int
    halted: bool
    steps: int            # N at halt, or max_steps if not halted
    odd_count: int        # O_N
    c_final: int
    c_min: int
    h_bits_final: int


def simulate(h0: int = 8, max_steps: int = 10_000) -> Run:
    h, c, odd, cmin = h0, 0, 0, 0
    for n in range(max_steps):
        if h & 1:
            c -= 1
            odd += 1
        else:
            c += 2
        h += h >> 1
        cmin = min(cmin, c)
        if c == -1:
            return Run(h0, True, n + 1, odd, c, cmin, h.bit_length())
    return Run(h0, False, max_steps, odd, c, cmin, h.bit_length())


def trajectory(h0: int, N: int):
    """Return lists h[0..N], q[0..N-1], r[0..N-1]."""
    hs, qs, rs = [h0], [], []
    h = h0
    for _ in range(N):
        q, r = divmod(h, 2)
        qs.append(q)
        rs.append(r)
        h = 3 * q + r
        hs.append(h)
    return hs, qs, rs


def hydra_family(h_max: int = 64, max_steps: int = 10_000):
    return [simulate(h0, max_steps) for h0 in range(1, h_max + 1)]


if __name__ == "__main__":
    import json, sys
    ms = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    r = simulate(8, ms)
    print(json.dumps(r.__dict__))
