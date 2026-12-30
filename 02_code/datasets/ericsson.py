"""Ericsson 5G NSA on AERPAW (Dryad 10.5061/dryad.wh70rxx06): radio and throughput series of two flights.

Traffic direction: the iperf3 client runs on the UAV in reverse mode ("remote host ... is
sending"), so the measured throughput is *downlink*.  It is stored under that name and is
never used as an uplink rate without saying so.  What the battery needs is the uplink, which
the data set does not contain.  The importer therefore also stores the quantity from which the
battery derives it: the received power of the 5G reference signals (NR RSRP), a measurement of
the channel itself.  The conversion into a rate is a model and belongs to the battery
(03_configs/E08.json, "uplink_model"), not to the import.

Per-slot series (0.25 s, close to the 0.27-0.28 s between two radio records):
* RSRP: the most recent record at the end of the slot; ``null`` when that record has no NR
  values, which is how the modem reports that the 5G leg is down;
* downlink goodput: the iperf3 report whose one-second interval contains the end of the slot.

Windows: ten consecutive blocks of 72 s from the first throughput record at 29 m or more, which
cover the cruise at 30 m (731-732 s) of each flight.  The rule uses no scheduling result.

Usage: python -m datasets.ericsson
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import math
import re
import statistics
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "04_data" / "raw" / "dryad_ericsson" / "Ericsson_Amir.zip"
OUT = ROOT / "04_data" / "processed" / "ericsson"
SLOT_S, WINDOW_S, WINDOWS, CRUISE_M = 0.25, 72, 10, 29.0
FLIGHTS = {"yaw315": "2023-09-15_11_32_13", "yaw45": "2023-10-26_12_25_53"}
TOWER = (35.727487047024084, -78.69594208319383)  # LW1, from the example.m of the depositors


def table(archive: zipfile.ZipFile, flight: str, name: str) -> list[dict]:
    """Rows of a processed CSV: time in seconds, position and the metric (None when empty)."""
    rows = csv.reader(io.TextIOWrapper(archive.open(f"Dryad/{flight}/{name}"), encoding="utf-8"))
    head = next(rows)
    if head[:5] != ["ID", "Time and date", "Longitude", "Latitude", "Altitude"] or len(head) != 6:
        raise ValueError(f"{flight}/{name}: unexpected columns {head}")
    out = [{"t": dt.datetime.fromisoformat(r[1]).timestamp(), "lon": float(r[2]), "lat": float(r[3]), "alt": float(r[4]), "v": float(r[5]) if r[5] not in ("", "NaN", "nan") else None} for r in rows]
    if any(b["t"] <= a["t"] for a, b in zip(out[:-1], out[1:])):
        raise ValueError(f"{flight}/{name}: the time stamps do not increase")
    return out


def iperf_log(archive: zipfile.ZipFile, flight: str, stem: str) -> tuple[str, list[tuple[float, float]]]:
    """Direction line and (time, Mbit/s) of the raw client log."""
    text = archive.read(f"Dryad/{flight}/{stem}_iperfclient_log.txt").decode("utf-8", "replace")
    direction = next(line for line in text.splitlines() if "remote host" in line)
    reports = []
    for line in text.splitlines():
        m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)\] \[\s*\d+\]\s+([\d.]+)-([\d.]+)\s+sec\s+[\d.]+ \w?Bytes\s+([\d.]+) (\w?)bits/sec", line)
        if m and float(m[3]) - float(m[2]) < 1.5:
            reports.append((dt.datetime.fromisoformat(m[1]).timestamp(), float(m[4]) * {"K": 1e-3, "M": 1.0, "G": 1e3}[m[5]]))
    return direction.split("] ", 1)[1], reports


def horizontal(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat = math.radians((a[0] + b[0]) / 2)
    return math.hypot((a[0] - b[0]) * 111_320.0, (a[1] - b[1]) * 111_320.0 * math.cos(lat))


def last_at(rows: list[dict], t: float, start: int) -> int:
    while start + 1 < len(rows) and rows[start + 1]["t"] <= t:
        start += 1
    return start


def quantiles(values: list[float]) -> dict[str, float]:
    q = statistics.quantiles(values, n=20, method="inclusive")
    return {"min": min(values), "p05": q[0], "median": statistics.median(values), "mean": statistics.fmean(values), "p95": q[-1], "max": max(values)}


def main() -> None:
    published = {f["file"]: f["sha256"] for f in json.loads((ROOT / "04_data" / "manifests" / "ericsson.json").read_text(encoding="utf-8"))["files"]}
    for name, digest in published.items():
        if hashlib.sha256((ARCHIVE.parent / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name}: the SHA-256 differs from the one published by Dryad")
    OUT.mkdir(parents=True, exist_ok=True)
    result, audit = {"slot_s": SLOT_S, "window_s": WINDOW_S, "windows": WINDOWS, "flights": {}}, {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for flight, stem in FLIGHTS.items():
            goodput, rsrp = table(archive, flight, "input_throughput_with_header.csv"), table(archive, flight, "inputf2_rsrp_with_header.csv")
            sinr, cell = table(archive, flight, "inputf2_sinr_with_header.csv"), table(archive, flight, "inputf2_cellid_with_header.csv")
            direction, reports = iperf_log(archive, flight, stem)
            logged = {round(t, 3): v for t, v in reports}
            differ = sum(abs(logged.get(round(r["t"], 3), math.inf) - r["v"]) > 1e-9 for r in goodput)
            cruise = [r for r in goodput if r["alt"] >= CRUISE_M]
            begin, end = cruise[0]["t"], cruise[-1]["t"]
            slots = int(WINDOW_S * WINDOWS / SLOT_S)
            if begin + slots * SLOT_S > end:
                raise ValueError(f"{flight}: the windows leave the cruise")
            series, down, where, ages, i, g = [], [], [], [], 0, 0
            for k in range(slots):
                stop = begin + (k + 1) * SLOT_S
                i = last_at(rsrp, stop, i)
                while goodput[g]["t"] < stop:
                    g += 1
                series.append(rsrp[i]["v"])
                down.append(goodput[g]["v"])
                ages.append(stop - rsrp[i]["t"])
                where.append((round(rsrp[i]["lat"], 7), round(rsrp[i]["lon"], 7)))
            inside = [r for r in rsrp if begin <= r["t"] <= begin + slots * SLOT_S]
            known = [r["v"] for r in inside if r["v"] is not None]
            gaps, open_at = [], None
            for r in rsrp:
                if r["v"] is None and open_at is None:
                    open_at = r["t"]
                elif r["v"] is not None and open_at is not None:
                    gaps.append({"start_s": round(open_at - begin, 3), "duration_s": round(r["t"] - open_at, 3)})
                    open_at = None
            result["flights"][flight] = {"date": stem[:10], "cruise_start": dt.datetime.fromtimestamp(begin).isoformat(), "nr_rsrp_dbm": series, "downlink_mbps": down, "position": where}
            audit[flight] = {
                "direction_line_of_the_raw_log": direction, "goodput_rows": len(goodput), "goodput_rows_that_differ_from_the_raw_log": differ, "radio_rows": len(rsrp),
                "median_time_between_radio_rows_s": statistics.median(b["t"] - a["t"] for a, b in zip(rsrp[:-1], rsrp[1:])), "cruise_s": end - begin,
                "altitude_m_in_windows": [min(r["alt"] for r in inside), max(r["alt"] for r in inside)], "distance_to_tower_m": [min(horizontal(p, TOWER) for p in where), max(horizontal(p, TOWER) for p in where)],
                "largest_age_of_a_radio_sample_s": max(ages), "nr_rsrp_dbm": quantiles(known), "nr_sinr_db": quantiles([r["v"] for r in sinr if r["v"] is not None and begin <= r["t"] <= begin + slots * SLOT_S]),
                "nr_cells": sorted({r["v"] for r in cell if r["v"] is not None}), "downlink_mbps_in_windows": quantiles([r["v"] for r in goodput if begin <= r["t"] <= begin + slots * SLOT_S]),
                "slots_without_nr": sum(v is None for v in series), "nr_gaps_in_windows": [x for x in gaps if 0 <= x["start_s"] < slots * SLOT_S]}
    a, b = (result["flights"][f]["position"] for f in FLIGHTS)
    apart = [horizontal(p, q) for p, q in zip(a, b)]
    audit["distance_between_the_flights_at_the_same_elapsed_time_m"] = quantiles(apart)
    (OUT / "flights.json").write_text(json.dumps(result), encoding="utf-8")
    (OUT / "audit.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
    print(json.dumps(audit, indent=1))


if __name__ == "__main__":
    main()
