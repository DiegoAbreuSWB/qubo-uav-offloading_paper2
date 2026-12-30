"""Link derivation, windows and the one-factor design of the battery with the Ericsson flights."""

import math

import numpy as np
import pytest

from batteries import e08_ericsson as e08

CONDITIONS = {c["name"]: c for c in e08.CFG["conditions"]}
MODEL = e08.CFG["uplink_model"]


def test_uplink_rate_by_hand():
    # 5 W over 3276 subcarriers: 1.836 dBm each.  -100 dBm received: gain -101.836 dB.  0.2 W (23.010 dBm) arrives
    # with -78.826 dBm; noise in 100 MHz with a 7 dB noise figure: -87 dBm.  SNR 8.174 dB = 6.568.
    expected = 0.2 * 0.5 * 100e6 * math.log2(1 + 10 ** 0.8174)
    assert e08.uplink(np.array([-100.0]), MODEL)[0] == pytest.approx(expected, rel=1e-3)
    assert expected == pytest.approx(29.2e6, rel=2e-3)


def test_missing_leg_has_no_rate_and_rate_grows_with_power():
    rate = e08.uplink(np.array([np.nan, -114.0, -100.0, -86.0]), MODEL)
    assert rate[0] == 0 and np.all(np.diff(rate) > 0)


def test_windows_cover_the_series_once():
    for flight, data in e08.DATA["flights"].items():
        whole = np.concatenate([e08.link(flight, w, "downlink") for w in range(e08.DATA["windows"])])
        assert np.array_equal(whole, np.array(data["downlink_mbps"]) * 1e6)
        assert len(whole) == len(data["nr_rsrp_dbm"]) == 2880


@pytest.mark.parametrize("flight", ["yaw45", "yaw315"])
@pytest.mark.parametrize("n", [25, 40])
def test_regimes_differ_only_in_the_input_size(flight, n):
    for seed in (700_200, 700_207):
        a, b = (e08.parts(CONDITIONS[f"{flight}-{r}-n{n}"], seed) for r in ("data", "work"))
        assert np.array_equal(a[2], b[2]) and a[0] == b[0]
        for s, t in zip(a[1], b[1]):
            assert s.bits == pytest.approx(8 * t.bits) and s.cycles == pytest.approx(t.cycles)
            assert (s.release, s.priority, s.critical, s.drone) == (t.release, t.priority, t.critical, t.drone)


def test_what_the_planner_sees():
    c, seed = CONDITIONS["yaw45-data-n25"], 700_203
    real, mean, other = (e08.parts(c, seed, known)[2][0, 0] for known in ("link", "window mean", "other flight"))
    assert np.ptp(mean) == 0 and mean[0] == pytest.approx(real.mean())
    assert np.array_equal(other, e08.link("yaw315", 3, "uplink")) and not np.array_equal(other, real)


def test_factor_scales_the_rate():
    base, half = (e08.parts(CONDITIONS[f"yaw45-data-n25{t}"], 700_201)[2] for t in ("", "-x0.5"))
    assert np.allclose(half, base / 2)
