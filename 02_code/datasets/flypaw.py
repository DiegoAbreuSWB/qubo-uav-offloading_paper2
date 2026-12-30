"""AERPAW-FlyPaw (Dryad 10.5061/dryad.0gb5mkm8d): uplink replay series.

Traffic direction: the iperf3 client runs on the drone and the server
(172.16.0.1) at the base station, so the measured TCP flow is *uplink*.  The rate
used here is the goodput reported by the *receiver* (server log); the client JSON
stores the sender-side rate, which also counts bytes still in socket buffers.

Per-second link series: a goodput sample times the part of the second in which the
radio link existed.
* The sample is the most recent valid one (sample and hold) if it is at most
  ``MAX_AGE_S`` old, otherwise the next valid one if it follows within ``MAX_AGE_S``,
  otherwise ``null`` (unknown).  Failed iperf attempts ("Connection reset by peer")
  are tool failures: they are counted and never turned into zero throughput.
* The link is lost from a logged radio-link failure until the next connection.  The
  line ``--- disconnected ---`` alone is not evidence of a loss: the UE also prints
  it after a normal release for inactivity and reconnects within milliseconds when
  there is data again.  Such idle seconds keep the held sample.

Windows: consecutive, non-overlapping blocks of 150 s, at most two per flight, from
the first second in which the UAV is airborne (above 1 m) and a valid sample exists;
a block without any valid sample ends the flight.  The rule uses no scheduling result.

Usage: python -m datasets.flypaw
"""

from __future__ import annotations

import collections
import datetime as dt
import json
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "04_data" / "raw" / "dryad_flypaw"
OUT = ROOT / "04_data" / "processed" / "flypaw"
WINDOW_S, PER_FLIGHT, MAX_AGE_S, AIRBORNE_M = 150, 2, 30, 1.0
FLIGHTS = {
    "2022-01-13": dict(server="2022-01-13_135715_iperfserver_log.txt", ue="2022-01-13_135723_radio_log.txt", client="iperf3_20220113-135727.json", vehicle="2022-01-13_135723_vehicleOut.txt"),
    "2022-03-11": dict(server="2022-03-11_12_01_50_iperfserver_log.txt", ue="2022-03-11_12_02_18_radio_log.txt", client="iperf3_20220311-120218.json", telemetry="telemetry_20220311-120218.json"),
}
# Log stamps are local time at the test site (UTC-5) and are parsed here as naive local times of
# the analysis machine; epoch seconds of the client are shifted to the same naive reference.
EST_OFFSET_S = 5 * 3600 + dt.datetime(2022, 1, 13).astimezone().utcoffset().total_seconds()
STAMP = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)\] (.*)")


def stamped(name: str):
    with open(RAW / name, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = STAMP.match(line.rstrip("\n"))
            if m:
                yield dt.datetime.fromisoformat(m[1]), m[2]


def server_tests(name: str) -> list[dict]:
    tests, current = [], None
    for t, text in stamped(name):
        if text.startswith("Accepted connection"):
            current = {"t": t, "mbps": None}
            tests.append(current)
        m = re.search(r"[\d.]+-([\d.]+)\s+sec\s+[\d.]+\s+\w?Bytes\s+([\d.]+)\s+(\w?)bits/sec\s+receiver", text)
        if m and current is not None:
            current["mbps"] = float(m[2]) * {"K": 1e-3, "M": 1.0, "": 1e-6}[m[3]]
            current["duration_s"] = float(m[1])
    return tests


def losses(name: str) -> list[tuple[float, float]]:
    """(start, end) of every logged loss of the radio link, in seconds of the UE clock."""
    spans, start = [], None
    for t, text in stamped(name):
        if "Detected Radio-Link Failure" in text and start is None:
            start = t.timestamp()
        elif text.strip() == "RRC Connected" and start is not None:
            spans.append((start, t.timestamp()))
            start = None
    return spans + ([(start, math.inf)] if start is not None else [])


def printed_disconnected(name: str) -> list[int]:
    return sorted({int(t.timestamp()) for t, text in stamped(name) if "disconnected" in text})


def lost_part(spans: list[tuple[float, float]], s: int) -> float:
    """Part of the second [s, s+1) without a radio link."""
    return min(1.0, sum(max(0.0, min(b, s + 1) - max(a, s)) for a, b in spans))


def positions(spec: dict) -> dict[int, tuple[float, float, float]]:
    out = {}
    if "vehicle" in spec:
        for line in open(RAW / spec["vehicle"], encoding="utf-8"):
            f = line.strip().split(",")
            out[int(dt.datetime.fromisoformat(f[5]).timestamp())] = (float(f[2]), float(f[1]), float(f[3]))
    else:
        for line in open(RAW / spec["telemetry"], encoding="utf-8"):
            if line.strip():
                p = json.loads(line)["telemetry"]["position"]
                out[int(dt.datetime.fromisoformat(p[3]).replace(tzinfo=None).timestamp())] = (p[0], p[1], p[2])
    return out


def client_time(record: dict) -> float:
    """Start of a test on the drone clock (epoch seconds are whole in the January file)."""
    if "location4d" in record and len(record["location4d"]) > 3:
        return dt.datetime.fromisoformat(record["location4d"][3]).replace(tzinfo=None).timestamp()
    return float(record["unixsecs"]) - EST_OFFSET_S


def metres(a, b) -> float:
    lat = math.radians((a[0] + b[0]) / 2)
    return math.hypot((a[0] - b[0]) * 111_320.0, (a[1] - b[1]) * 111_320.0 * math.cos(lat))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    result, audit = {"window_s": WINDOW_S, "windows": []}, {}
    for flight, spec in FLIGHTS.items():
        tests = server_tests(spec["server"])
        valid = [t for t in tests if t["mbps"] is not None]
        # The March file wraps each record in "iperfResults"; the January file stores it flat.
        client = [r.get("iperfResults", r) for r in (json.loads(l) for l in open(RAW / spec["client"], encoding="utf-8") if l.strip())]
        kinds = collections.Counter(c["connection"] for c in client)
        # Clock check: client and server stamp the same tests on different hosts.
        ok = [c for c in client if c["connection"] == "ok"]
        paired = len(valid) == len(ok)
        offsets = [t["t"].timestamp() - client_time(c) for t, c in zip(valid, ok)] if paired else []
        ratio = [c["mbps"] / t["mbps"] for t, c in zip(valid, ok)] if paired else []
        lost, idle_or_lost, where = losses(spec["ue"]), printed_disconnected(spec["ue"]), positions(spec)
        home = where[min(where)]
        airborne = min(s for s, p in where.items() if p[2] > AIRBORNE_M)
        first = max(int(valid[0]["t"].timestamp()), airborne)
        audit[flight] = {
            "tests_on_server": len(tests), "valid_receiver_samples": len(valid), "client_records": len(client), "client_status": dict(kinds),
            "receiver_mbps_min_median_max": [min(t["mbps"] for t in valid), statistics.median(t["mbps"] for t in valid), max(t["mbps"] for t in valid)],
            # Stamps of different moments of a test (server: at the end; client: at the start in January and at the end in March), so not a clock offset.
            "server_minus_client_stamp_s_median": statistics.median(offsets) if offsets else None, "server_minus_client_stamp_s_range": [min(offsets), max(offsets)] if offsets else None,
            "sender_to_receiver_ratio_median": statistics.median(ratio) if ratio else None,
            "seconds_printed_disconnected": len(idle_or_lost), "of_these_after_a_radio_link_failure": sum(lost_part(lost, s) > 0 for s in idle_or_lost),
            "radio_link_failures": [{"start": dt.datetime.fromtimestamp(a).isoformat(), "duration_s": round(b - a, 3) if math.isfinite(b) else None} for a, b in lost],
            "airborne_from": dt.datetime.fromtimestamp(airborne).isoformat(),
            "first_sample": valid[0]["t"].isoformat(), "last_sample": valid[-1]["t"].isoformat()}
        for w in range(PER_FLIGHT):
            begin = first + w * WINDOW_S
            inside_tests = [t for t in valid if begin <= t["t"].timestamp() < begin + WINDOW_S]
            if not inside_tests:
                break
            series, down, ages, unknown, backfilled = [], [], [], 0, 0
            for s in range(begin, begin + WINDOW_S):
                past = [t for t in valid if t["t"].timestamp() < s + 1]
                later = [t for t in valid if 0 <= t["t"].timestamp() - s <= MAX_AGE_S]
                age = s - past[-1]["t"].timestamp() if past else None
                gone = lost_part(lost, s)
                if gone == 1.0:
                    series.append(0.0)
                elif age is not None and age <= MAX_AGE_S:
                    series.append(past[-1]["mbps"] * (1.0 - gone))
                    ages.append(max(0.0, age))
                elif later:
                    series.append(later[0]["mbps"] * (1.0 - gone))
                    backfilled += 1
                else:
                    series.append(None)
                    unknown += 1
                down.append(gone)
            inside = [p for s, p in where.items() if begin <= s < begin + WINDOW_S]
            known = [v for v in series if v is not None]
            stamps = [t["t"].timestamp() for t in inside_tests]
            result["windows"].append({
                "id": f"{flight}/w{w + 1}", "flight": flight, "start": dt.datetime.fromtimestamp(begin).isoformat(), "mbps": series, "lost": [round(g, 6) for g in down],
                "valid_tests": len(inside_tests), "measured_s": sum(t["duration_s"] for t in inside_tests), "longest_gap_between_tests_s": max(b - a for a, b in zip(stamps[:-1], stamps[1:])),
                "sample_mbps_min_median_max": [min(t["mbps"] for t in inside_tests), statistics.median(t["mbps"] for t in inside_tests), max(t["mbps"] for t in inside_tests)],
                "outage_s": sum(down), "fully_lost_s": sum(g == 1.0 for g in down), "unknown_s": unknown, "backfilled_s": backfilled, "mean_mbps": sum(known) / len(known),
                "mean_sample_age_s": sum(ages) / len(ages),
                "altitude_m_range": [min(p[2] for p in inside), max(p[2] for p in inside)], "max_distance_from_home_m": max(metres(p, home) for p in inside), "position_records": len(inside)})
    (OUT / "windows.json").write_text(json.dumps(result, indent=1))
    (OUT / "audit.json").write_text(json.dumps(audit, indent=1))
    print(json.dumps(audit, indent=1))
    for w in result["windows"]:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in w.items() if k not in ("mbps", "lost")})
        print("   ", [None if v is None else round(v, 1) for v in w["mbps"][::10]])


if __name__ == "__main__":
    main()
