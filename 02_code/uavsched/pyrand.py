"""CPython-compatible Mersenne Twister, callable from compiled code.

The published experiments draw every random number through ``random.Random``
(``choice`` and ``random``).  This module reproduces those streams exactly in
Numba so that the compiled annealing kernel can be checked bit for bit against
the results that were already published, instead of only "in distribution".

Reproduced behaviour (CPython 3.12):

* ``Random(seed)`` for a non-negative int: ``init_by_array`` over its 32-bit words;
* ``Random.random()``: 53-bit float built from two 32-bit outputs;
* ``Random.choice(seq)`` / ``_randbelow(n)``: rejection sampling on
  ``getrandbits(n.bit_length())``.

State layout: ``uint32[625]``; the last entry is the position index.
"""

from __future__ import annotations

import numpy as np
from numba import njit

N = 624
M = 397


@njit(cache=True)
def _init_genrand(state, s):
    state[0] = np.uint32(s)
    for i in range(1, N):
        prev = np.uint64(state[i - 1])
        state[i] = np.uint32((np.uint64(1812433253) * (prev ^ (prev >> np.uint64(30))) + np.uint64(i)) & np.uint64(0xFFFFFFFF))
    state[N] = np.uint32(N)


@njit(cache=True)
def seed_state(seed):
    """Equivalent of ``random.Random(seed)`` for 0 <= seed < 2**63."""
    state = np.zeros(N + 1, dtype=np.uint32)
    value = np.uint64(seed)
    key = np.zeros(2, dtype=np.uint64)
    key[0] = value & np.uint64(0xFFFFFFFF)
    key[1] = value >> np.uint64(32)
    length = 2 if key[1] > 0 else 1
    _init_genrand(state, 19650218)
    i, j = 1, 0
    mask = np.uint64(0xFFFFFFFF)
    for _ in range(max(N, length)):
        prev = np.uint64(state[i - 1])
        mixed = np.uint64(state[i]) ^ (((prev ^ (prev >> np.uint64(30))) * np.uint64(1664525)) & mask)
        state[i] = np.uint32((mixed + key[j] + np.uint64(j)) & mask)
        i += 1
        j += 1
        if i >= N:
            state[0] = state[N - 1]
            i = 1
        if j >= length:
            j = 0
    for _ in range(N - 1):
        prev = np.uint64(state[i - 1])
        mixed = np.uint64(state[i]) ^ (((prev ^ (prev >> np.uint64(30))) * np.uint64(1566083941)) & mask)
        state[i] = np.uint32((mixed + (np.uint64(1) << np.uint64(32)) - np.uint64(i)) & mask)
        i += 1
        if i >= N:
            state[0] = state[N - 1]
            i = 1
    state[0] = np.uint32(0x80000000)
    state[N] = np.uint32(N)
    return state


@njit(cache=True)
def _refill(state):
    upper, lower, matrix = np.uint32(0x80000000), np.uint32(0x7FFFFFFF), np.uint32(0x9908B0DF)
    for kk in range(N):
        y = (state[kk] & upper) | (state[(kk + 1) % N] & lower)
        value = state[(kk + M) % N] ^ (y >> np.uint32(1))
        if y & np.uint32(1):
            value ^= matrix
        state[kk] = value
    state[N] = np.uint32(0)


@njit(cache=True)
def next_u32(state):
    if state[N] >= N:
        _refill(state)
    y = state[np.int64(state[N])]
    state[N] += np.uint32(1)
    y ^= y >> np.uint32(11)
    y ^= (y << np.uint32(7)) & np.uint32(0x9D2C5680)
    y ^= (y << np.uint32(15)) & np.uint32(0xEFC60000)
    y ^= y >> np.uint32(18)
    return y


@njit(cache=True)
def next_float(state):
    """``Random.random()``."""
    a = np.int64(next_u32(state) >> np.uint32(5))
    b = np.int64(next_u32(state) >> np.uint32(6))
    return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def randbelow(state, n):
    """``Random._randbelow(n)`` for 1 <= n < 2**32."""
    bits = 0
    m = n
    while m > 0:
        bits += 1
        m >>= 1
    shift = np.uint32(32 - bits)
    r = np.int64(next_u32(state) >> shift)
    while r >= n:
        r = np.int64(next_u32(state) >> shift)
    return r
