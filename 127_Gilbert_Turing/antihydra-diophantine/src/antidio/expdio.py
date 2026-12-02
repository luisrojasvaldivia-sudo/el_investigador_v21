"""Horizon-free exponential-Diophantine encoding of hydra halting.

Unknowns (natural numbers): N, B, BN, H, Q, R, hN, O, t, plus the two
binomial-parity witnesses.  With m = N + 4 and base B = 2^m:

  (X1)  B  = 2^(N+4)                          exponential
  (X2)  BN = B^N                              exponential
  (D1)  H  = 2 Q + R + hN * BN                digits of H below N are 2q_k + r_k
  (D2)  H  = h0 + B (3 Q + R)                 recursion h_{k+1} = 3 q_k + r_k
  (M1)  C(M1, R) odd,  M1 = (BN-1)/(B-1)      every digit r_k in {0,1}
  (M2)  C((B/4-1) M1, Q) odd                  every digit q_k < B/4  (no carries)
  (C1)  R = t (B-1) + O,  O <= N              O = sum of digits of R = odd count
  (C2)  2 N - 3 O + 1 = 0                      counter reaches -1 after N steps

Lemma (soundness).  Under (M1),(M2) the base-B digits of 2Q+R are exactly
2 q_k + r_k < B/2 + 1 < B, and the digits of 3Q+R are < 3B/4 + 1 < B, so no
carries occur in (D1),(D2); digit 0 of (D2) forces 2q_0+r_0 = h0 and digit
k+1 forces 2q_{k+1}+r_{k+1} = 3q_k + r_k, i.e. h_{k+1} = h_k + floor(h_k/2)
with r_k the parity of h_k.  (C1) gives O = sum r_k because sum r_k <= N < B-1.
Conversely the true trajectory satisfies every equation because
h_k <= h0 (3/2)^k < h0 2^k <= 2^(N+3) = B/2 for h0 <= 8 (and for general h0
one takes m = N + 1 + bitlength(h0)).
"""
from __future__ import annotations
from math import comb
from .antihydra import trajectory


def witness(h0: int, N: int, use_comb: bool = False):
    """Build the witness for an instance halting at exactly N and return a dict
    of equation residuals / parity checks (all zero / True when sound)."""
    m = N + 1 + h0.bit_length()
    B = 2 ** m
    BN = B ** N
    hs, qs, rs = trajectory(h0, N)
    H = sum(hs[k] * B ** k for k in range(N + 1))
    Q = sum(qs[k] * B ** k for k in range(N))
    R = sum(rs[k] * B ** k for k in range(N))
    hN = hs[N]
    O = sum(rs)
    M1 = (BN - 1) // (B - 1)
    t, O2 = divmod(R, B - 1)
    out = {
        "X1_B": B - 2 ** m,
        "X2_BN": BN - B ** N,
        "D1": H - (2 * Q + R + hN * BN),
        "D2": H - (h0 + B * (3 * Q + R)),
        "C1_mod": O2 - O if O < B - 1 else None,
        "C2": 2 * N - 3 * O + 1,
        "M1_lucas": (R & ~M1) == 0,
        "M2_lucas": (Q & ~((B // 4 - 1) * M1)) == 0,
    }
    if use_comb:
        out["M1_comb_odd"] = comb(M1, R) % 2 == 1
        out["M2_comb_odd"] = comb((B // 4 - 1) * M1, Q) % 2 == 1
    out["bits_B"] = B.bit_length()
    out["bits_H"] = H.bit_length()
    return out


UNKNOWNS = ["N", "B", "BN", "H", "Q", "R", "hN", "O", "t"]
EXPONENTIALS = ["B = 2^(N+4)", "BN = B^N"]
BINOMIALS = ["C(M1,R)", "C((B/4-1)M1,Q)"]
