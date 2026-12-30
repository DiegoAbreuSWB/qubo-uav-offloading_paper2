"""Rules by which a repeated result is compared with the recorded one (verify.replay and reproduce_small).

Another processor or numerical library rounds elementary functions and sums differently in the last digits.  The
rules separate that from a different result.  The recorded values are never changed.

1. Text, truth values, and integers (schedules, counts, feasibility, solver status) must be equal.
2. Real numbers must agree within TOLERANCE, relative or absolute.  It is the precision to which the paired
   statistics round cost differences before they are ranked (``uavsched.stats.DECIMALS``).
3. QAOA angles that are optimised again are the end point of an iterative search, which stops at a finite step.  A
   change in the last digit of one cost gives another path and slightly different angles.  The angles and the path
   are therefore not compared.  What they achieve must agree within PRINTED, half a unit of the last digit that the
   paper prints (0.1 percentage points for a probability, 0.001 for a gap normalised by the cost range).
   Circuits at the stored angles need no search and fall under rule 2: they must give the recorded values.
4. The procedure of the first submission makes one search from one start, with a cap on the evaluations, for r=2 and
   r=3.  Where such a search ends depends on the rounding, and no fixed tolerance describes the difference.  Its
   recorded values are checked at the stored angles (rule 2).  A new search that ends elsewhere is listed in the report
   with its deviation; it is not counted as an error and not hidden.
"""

from __future__ import annotations

import math

from uavsched.stats import DECIMALS

TOLERANCE = 10.0 ** -DECIMALS
PRINTED = 5e-4


def deviation(a: float, b: float) -> float:
    """Absolute difference for small numbers and relative difference for large ones."""
    return abs(a - b) / max(1.0, abs(a), abs(b))


def compare(a, b, tolerance: float = TOLERANCE) -> tuple[bool, float]:
    """(equal under rules 1 and 2, largest deviation between two real numbers)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False, math.inf
        a, b = list(a.values()), [b[k] for k in a]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False, math.inf
        parts = [compare(x, y, tolerance) for x, y in zip(a, b)]
        return all(p[0] for p in parts), max((p[1] for p in parts), default=0.0)
    if isinstance(a, float) or isinstance(b, float):
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in (a, b)):
            return False, math.inf
        d = deviation(a, b)
        return d <= tolerance, d
    return (type(a) is type(b) and a == b), 0.0
