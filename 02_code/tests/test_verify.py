"""The verifiers accept another rounding and still report every real change."""

import copy
import math

from verify.compare import PRINTED, TOLERANCE, compare
from verify.replay import at_recorded_angles, differences, recorded

FOUND = {"added": set(), "rounded": 0, "largest_deviation": 0.0, "searched_again": 0, "largest_deviation_after_search": 0.0, "single_start_ended_elsewhere": []}


def changed(battery, row, **new):
    found = copy.deepcopy(FOUND)
    return differences(battery, [row], [{**row, **new}], found), found


def test_rounding_is_accepted_and_reported():
    row = {"job": "a", "cost": 157.58905895669523, "costs": [1.0, 8.654768726686822], "residual": 9.09e-13, "feasible": True, "runtime_s": 1.0}
    diff, found = changed("E00_qubo", row, cost=157.58905895669614, costs=[1.0, 8.654768726686825], residual=1.14e-12, runtime_s=9.0)
    assert diff == [] and found["rounded"] == 3 and 0 < found["largest_deviation"] < 1e-12


def test_real_changes_are_reported():
    row = {"job": "a", "cost": 157.589, "tasks": 12, "feasible": True, "status": "optimal", "schedule": [3, 4, 5], "share": 0.25}
    for new in ({"cost": 157.589 * (1 + 1e-8)}, {"cost": None}, {"tasks": 13}, {"feasible": False}, {"status": "time_limit"}, {"schedule": [3, 4, 6]}, {"schedule": [3, 4]}, {"share": 0.25 + 1e-8}):
        assert len(changed("E04", row, **new)[0]) == 1, new
    found = copy.deepcopy(FOUND)
    assert differences("E04", [row], [], found) and differences("E04", [row], [{k: v for k, v in row.items() if k != "cost"}], found)


def test_types_are_not_mixed():
    assert compare(1, 1.0)[0] and not compare(True, 1.0)[0] and not compare(True, 1)[0] and not compare("1", 1.0)[0] and not compare(None, 0.0)[0]
    assert not compare(math.nan, 1.0)[0]


def test_new_angle_search_is_judged_by_its_outcome():
    row = {"job": "r1", "hamiltonian": "16,306,-137|24,306,-129", "gammas": [9.9], "betas": [0.8], "expected": -200.0, "evaluations": 900, "scale": 443.0}
    span = (306 + 137) + (306 + 129)
    diff, found = changed("E10_angles", row, gammas=[9.90004], betas=[0.80001], evaluations=903, expected=-200.0 + 0.5 * PRINTED * span)
    assert diff == [] and found["searched_again"] == 3
    assert changed("E10_angles", row, expected=-200.0 + 2 * PRINTED * span)[0]
    assert changed("E10_angles", row, scale=443.0 + 1e-5)[0]


def test_stored_angles_have_no_wider_tolerance():
    row = {"job": "i", "kind": "statevector", "protocol": "full_range", "gammas": [9.9], "betas": [0.8], "success": 0.5471426599}
    assert changed("E10", row, success=0.5471426599 + 6.8e-5)[0] and changed("E10", row, gammas=[9.90001])[0]
    assert changed("E10", {**row, "protocol": "first_submission", "r": 1}, success=0.5471426599 + 6.8e-5)[0] == []
    assert changed("E10", {**row, "protocol": "first_submission", "r": 1}, success=0.558)[0]


def test_single_start_searches_are_listed():
    row = {"job": "i", "kind": "statevector", "protocol": "first_submission", "r": 2, "gammas": [1.0, 2.0], "betas": [0.8, 0.4], "success": 0.2521, "optimum": -266.5}
    diff, found = changed("E10", row, success=0.2635)
    assert diff == [] and len(found["single_start_ended_elsewhere"]) == 1 and found["single_start_ended_elsewhere"][0]["recorded"] == 0.2521
    assert changed("E10", row, optimum=-266.4)[0]  # everything that does not come from the search stays strict


def test_recorded_values_are_checked_at_the_recorded_angles():
    from batteries.e10_qaoa import build_jobs
    job = build_jobs()[0]
    old = recorded("E10", {job["job"]})[job["job"]]
    assert at_recorded_angles("E10", job, old) <= TOLERANCE
    row = next(r for r in old if r.get("protocol") == "first_submission" and r["r"] == 2)
    row["success"] += 1e-6
    assert at_recorded_angles("E10", job, old) > TOLERANCE


def test_single_start_exception_is_limited_to_the_old_protocol():
    row = {"job": "i", "kind": "statevector", "protocol": "full_range", "r": 2, "gammas": [1.0, 2.0], "betas": [0.8, 0.4], "success": 0.2521}
    diff, found = changed("E10", row, success=0.2635)
    assert diff and not found["single_start_ended_elsewhere"]


def test_tolerance_is_that_of_the_statistics():
    assert TOLERANCE == 1e-9
