from __future__ import annotations

import csv
import importlib.util
import json
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

import run_article_extended_experiments as exp


OUTPUT_DIR = Path("outputs") / "fake_backend_noise"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Explicit, reproducible per-profile seed offsets -- NOT derived from
# Python's built-in hash(). Python randomizes str hash() between process
# invocations by default (PYTHONHASHSEED), so `hash(profile.name) %
# 10_000` would produce a DIFFERENT offset -- and therefore different
# noisy samples -- on every independent run of this script, even with the
# same `seed` argument. The 5 keys below are exactly PROFILES' names;
# adding a profile without adding its offset here is a deliberate
# KeyError, not a silent fallback.
PROFILE_SEED_OFFSETS = {
    "ideal_noiseless": 0,
    "ibm_fake_sherbrooke_127_like_low_noise": 1000,
    "ibm_fake_sherbrooke_127_like_medium_noise": 2000,
    "ibm_fake_osprey_433_like_medium_noise": 3000,
    "ibm_fake_osprey_433_like_high_noise": 4000,
}


@dataclass(frozen=True)
class NoiseProfile:
    name: str
    qubits: int
    readout_error: float
    one_qubit_error: float
    two_qubit_error: float
    crosstalk: float
    shots: int
    qaoa_layers: int


PROFILES = [
    NoiseProfile(
        name="ideal_noiseless",
        qubits=10_000,
        readout_error=0.0,
        one_qubit_error=0.0,
        two_qubit_error=0.0,
        crosstalk=0.0,
        shots=512,
        qaoa_layers=1,
    ),
    NoiseProfile(
        name="ibm_fake_sherbrooke_127_like_low_noise",
        qubits=127,
        readout_error=0.012,
        one_qubit_error=0.0004,
        two_qubit_error=0.006,
        crosstalk=0.006,
        shots=512,
        qaoa_layers=1,
    ),
    NoiseProfile(
        name="ibm_fake_sherbrooke_127_like_medium_noise",
        qubits=127,
        readout_error=0.025,
        one_qubit_error=0.0010,
        two_qubit_error=0.014,
        crosstalk=0.015,
        shots=512,
        qaoa_layers=1,
    ),
    NoiseProfile(
        name="ibm_fake_osprey_433_like_medium_noise",
        qubits=433,
        readout_error=0.025,
        one_qubit_error=0.0010,
        two_qubit_error=0.014,
        crosstalk=0.015,
        shots=512,
        qaoa_layers=1,
    ),
    NoiseProfile(
        name="ibm_fake_osprey_433_like_high_noise",
        qubits=433,
        readout_error=0.045,
        one_qubit_error=0.0020,
        two_qubit_error=0.025,
        crosstalk=0.030,
        shots=512,
        qaoa_layers=1,
    ),
]


CONFIGS = [
    {
        "name": "tiny_exact",
        "tasks": 4,
        "critical": 2,
        "slots": 4,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "medium",
        "iterations": 900,
        "restarts": 3,
        "seeds": 30,
    },
    {
        "name": "small_medium",
        "tasks": 6,
        "critical": 2,
        "slots": 4,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "medium",
        "iterations": 1100,
        "restarts": 3,
        "seeds": 30,
    },
    {
        "name": "small_high",
        "tasks": 7,
        "critical": 3,
        "slots": 4,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "high",
        "iterations": 1200,
        "restarts": 3,
        "seeds": 30,
    },
    {
        "name": "medium_high",
        "tasks": 10,
        "critical": 4,
        "slots": 5,
        "edge_count": 1,
        "edge_capacity": 1,
        "pressure": "high",
        "iterations": 1500,
        "restarts": 3,
        "seeds": 30,
    },
    {
        "name": "multi_edge_medium",
        "tasks": 12,
        "critical": 4,
        "slots": 5,
        "edge_count": 2,
        "edge_capacity": 1,
        "pressure": "medium",
        "iterations": 1500,
        "restarts": 3,
        "seeds": 30,
    },
]


def package_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def std(values: list[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def ci95(values: list[float]) -> float:
    return 1.96 * std(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0


def profile_task_error_probability(profile: NoiseProfile, variables: int, terms: int, avg_options: float) -> float:
    if profile.name == "ideal_noiseless":
        return 0.0

    entangling_density = min(24.0, max(1.0, terms / max(1.0, variables)))
    oneq_survival = (1.0 - profile.one_qubit_error) ** (2.0 * profile.qaoa_layers)
    twoq_survival = (1.0 - profile.two_qubit_error) ** (entangling_density * profile.qaoa_layers)
    readout_survival = (1.0 - profile.readout_error) ** max(1.0, avg_options)

    gate_error = 1.0 - oneq_survival * twoq_survival
    readout_error = 1.0 - readout_survival

    return min(
        0.55,
        0.12 * gate_error + 0.45 * readout_error + profile.crosstalk,
    )


def noisy_assignment_sample(
    ideal_assignment: dict[int, tuple[str, int]],
    tasks,
    feasible,
    costs,
    profile: NoiseProfile,
    p_task: float,
    rng: random.Random,
) -> dict[int, tuple[str, int]]:
    sampled = dict(ideal_assignment)
    for task in tasks:
        if rng.random() >= p_task:
            continue

        options = feasible[task.id]
        if rng.random() < 0.65:
            ranked = sorted(options, key=lambda item: costs[(task.id, item[0], item[1])]["objective"])
            pool = ranked[: min(4, len(ranked))]
            sampled[task.id] = rng.choice(pool)
        else:
            sampled[task.id] = rng.choice(options)

    return sampled


def run_instance(config: dict, seed: int, profile: NoiseProfile) -> dict:
    tasks = exp.generate_instance(config, seed)
    feasible, costs = exp.build_costs(tasks, config)
    variables, terms = exp.qubo_size(tasks, feasible, costs, config)
    avg_options = variables / len(tasks)

    _, priority = exp.priority_aware(tasks, feasible, costs, config)
    priority_assignment, _ = exp.priority_aware(tasks, feasible, costs, config)
    arrival_assignment, arrival = exp.greedy_arrival(tasks, feasible, costs, config)
    initial_assignment = priority_assignment if priority["total_cost"] <= arrival["total_cost"] else arrival_assignment

    ideal_assignment, ideal_result = exp.simulated_annealing(
        tasks,
        feasible,
        costs,
        config,
        initial_assignment=initial_assignment,
        seed=seed + 7_000,
        iterations=config["iterations"],
        restarts=config["restarts"],
        method_name="ideal_qubo",
        neighbor_fn=exp.feasible_biased_neighbor,
    )

    _, exact_result = exp.exact_milp_equivalent(tasks, feasible, costs, config)
    fits_backend = variables <= profile.qubits
    p_task = profile_task_error_probability(profile, variables, terms, avg_options)
    rng = random.Random(seed + PROFILE_SEED_OFFSETS[profile.name])

    if not fits_backend:
        return {
            "config": config["name"],
            "seed": seed,
            "profile": profile.name,
            "fits_backend": False,
            "backend_qubits": profile.qubits,
            "required_logical_qubits": variables,
            "qubo_terms_est": terms,
            "task_error_probability": p_task,
            "ideal_cost": ideal_result["total_cost"],
            "raw_mean_cost": "",
            "best_shot_cost": "",
            "raw_deadline_mean": "",
            "best_shot_deadline": "",
            "raw_feasible_rate": "",
            "best_shot_feasible": "",
            "best_shot_matches_ideal": "",
            "best_shot_matches_exact": "",
            "raw_degradation_pct": "",
            "best_degradation_pct": "",
        }

    shot_results = []
    best_assignment = None
    best_result = None
    for _ in range(profile.shots):
        sampled = noisy_assignment_sample(ideal_assignment, tasks, feasible, costs, profile, p_task, rng)
        result = exp.evaluate_assignment("noisy_shot", sampled, tasks, costs, config)
        shot_results.append(result)
        if best_result is None or result["total_cost"] < best_result["total_cost"]:
            best_result = result
            best_assignment = sampled

    raw_costs = [float(result["total_cost"]) for result in shot_results]
    raw_deadlines = [float(result["deadline_success_rate"]) for result in shot_results]
    feasible_rate = mean(
        [
            1.0 if result["edge_overflow"] == 0 and result["local_overflow"] == 0 else 0.0
            for result in shot_results
        ]
    )
    best_feasible = best_result["edge_overflow"] == 0 and best_result["local_overflow"] == 0

    return {
        "config": config["name"],
        "seed": seed,
        "profile": profile.name,
        "fits_backend": True,
        "backend_qubits": profile.qubits,
        "required_logical_qubits": variables,
        "qubo_terms_est": terms,
        "task_error_probability": p_task,
        "ideal_cost": ideal_result["total_cost"],
        "raw_mean_cost": mean(raw_costs),
        "best_shot_cost": best_result["total_cost"],
        "raw_deadline_mean": mean(raw_deadlines),
        "best_shot_deadline": best_result["deadline_success_rate"],
        "raw_feasible_rate": feasible_rate,
        "best_shot_feasible": 1.0 if best_feasible else 0.0,
        "best_shot_matches_ideal": 1.0 if abs(best_result["total_cost"] - ideal_result["total_cost"]) < 1e-9 else 0.0,
        "best_shot_matches_exact": (
            1.0
            if exact_result is not None and abs(best_result["total_cost"] - exact_result["total_cost"]) < 1e-9
            else ("" if exact_result is None else 0.0)
        ),
        "raw_degradation_pct": 100.0 * (mean(raw_costs) - ideal_result["total_cost"]) / ideal_result["total_cost"],
        "best_degradation_pct": 100.0 * (best_result["total_cost"] - ideal_result["total_cost"]) / ideal_result["total_cost"],
    }


def summarize(rows: list[dict]) -> list[dict]:
    summaries = []
    for config in CONFIGS:
        for profile in PROFILES:
            group = [
                row
                for row in rows
                if row["config"] == config["name"] and row["profile"] == profile.name and row["fits_backend"]
            ]
            skipped = [
                row
                for row in rows
                if row["config"] == config["name"] and row["profile"] == profile.name and not row["fits_backend"]
            ]
            if not group:
                summaries.append(
                    {
                        "config": config["name"],
                        "profile": profile.name,
                        "runs": 0,
                        "skipped_runs": len(skipped),
                        "backend_qubits": profile.qubits,
                        "required_logical_qubits_mean": mean([float(row["required_logical_qubits"]) for row in skipped]) if skipped else "",
                        "task_error_probability_mean": "",
                        "ideal_cost_mean": "",
                        "raw_mean_cost": "",
                        "best_shot_cost_mean": "",
                        "raw_degradation_mean_pct": "",
                        "raw_degradation_ci95_pct": "",
                        "best_degradation_mean_pct": "",
                        "best_degradation_ci95_pct": "",
                        "raw_feasible_rate_mean": "",
                        "best_shot_feasible_rate": "",
                        "best_shot_ideal_match_rate": "",
                        "best_shot_exact_match_rate": "",
                    }
                )
                continue

            exact_values = [row["best_shot_matches_exact"] for row in group if row["best_shot_matches_exact"] != ""]
            raw_deg = [float(row["raw_degradation_pct"]) for row in group]
            best_deg = [float(row["best_degradation_pct"]) for row in group]
            summaries.append(
                {
                    "config": config["name"],
                    "profile": profile.name,
                    "runs": len(group),
                    "skipped_runs": len(skipped),
                    "backend_qubits": profile.qubits,
                    "required_logical_qubits_mean": mean([float(row["required_logical_qubits"]) for row in group]),
                    "task_error_probability_mean": mean([float(row["task_error_probability"]) for row in group]),
                    "ideal_cost_mean": mean([float(row["ideal_cost"]) for row in group]),
                    "raw_mean_cost": mean([float(row["raw_mean_cost"]) for row in group]),
                    "best_shot_cost_mean": mean([float(row["best_shot_cost"]) for row in group]),
                    "raw_degradation_mean_pct": mean(raw_deg),
                    "raw_degradation_ci95_pct": ci95(raw_deg),
                    "best_degradation_mean_pct": mean(best_deg),
                    "best_degradation_ci95_pct": ci95(best_deg),
                    "raw_feasible_rate_mean": mean([float(row["raw_feasible_rate"]) for row in group]),
                    "best_shot_feasible_rate": mean([float(row["best_shot_feasible"]) for row in group]),
                    "best_shot_ideal_match_rate": mean([float(row["best_shot_matches_ideal"]) for row in group]),
                    "best_shot_exact_match_rate": mean([float(value) for value in exact_values]) if exact_values else "",
                }
            )
    return summaries


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def svg_grouped_bars(path: Path, title: str, configs: list[str], series: dict[str, list[float]], y_label: str) -> None:
    width, height = 1120, 540
    ml, mr, mt, mb = 90, 35, 70, 120
    pw, ph = width - ml - mr, height - mt - mb
    colors = ["#4f46e5", "#0f766e", "#be123c", "#7c2d12", "#9333ea"]
    max_value = max([1.0] + [value for values in series.values() for value in values]) * 1.18
    group_w = pw / len(configs)
    bar_w = group_w / (len(series) + 1)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        f'<text x="{width/2}" y="34" text-anchor="middle" font-family="Arial" font-size="22" font-weight="700">{title}</text>',
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{height-mb}" stroke="#222"/>',
        f'<line x1="{ml}" y1="{height-mb}" x2="{width-mr}" y2="{height-mb}" stroke="#222"/>',
        f'<text x="26" y="{mt + ph/2}" text-anchor="middle" font-family="Arial" font-size="14" transform="rotate(-90 26 {mt + ph/2})">{y_label}</text>',
    ]
    for tick in range(6):
        value = max_value * tick / 5
        y = mt + ph - value / max_value * ph
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{width-mr}" y2="{y:.1f}" stroke="#e6e6e6"/>')
        parts.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{value:.1f}</text>')
    for s_idx, (name, values) in enumerate(series.items()):
        color = colors[s_idx % len(colors)]
        for c_idx, value in enumerate(values):
            x = ml + c_idx * group_w + s_idx * bar_w + bar_w * 0.5
            h = value / max_value * ph
            y = mt + ph - h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w*0.82:.1f}" height="{h:.1f}" fill="{color}" rx="3"/>')
    for c_idx, config in enumerate(configs):
        x = ml + c_idx * group_w + group_w * 0.45
        parts.append(f'<text x="{x:.1f}" y="{height-mb+25}" text-anchor="end" font-family="Arial" font-size="11" transform="rotate(-35 {x:.1f} {height-mb+25})">{config}</text>')
    for s_idx, name in enumerate(series):
        x = ml + (s_idx % 3) * 330
        y = height - 50 + (s_idx // 3) * 22
        parts.append(f'<rect x="{x}" y="{y-11}" width="13" height="13" fill="{colors[s_idx % len(colors)]}"/>')
        parts.append(f'<text x="{x+19}" y="{y}" font-family="Arial" font-size="12">{name}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "qiskit_available": package_available("qiskit"),
        "qiskit_aer_available": package_available("qiskit_aer"),
        "qiskit_ibm_runtime_available": package_available("qiskit_ibm_runtime"),
        "note": "Qiskit is optional. This run uses IBM fake-backend-like parametric noise profiles.",
        "profiles": [profile.__dict__ for profile in PROFILES],
    }
    (OUTPUT_DIR / "noise_backend_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    rows = []
    for config_index, config in enumerate(CONFIGS):
        print(f"Running noisy profile sweep for {config['name']}")
        for offset in range(config["seeds"]):
            seed = 90_000 + config_index * 10_000 + offset
            for profile in PROFILES:
                rows.append(run_instance(config, seed, profile))

    summaries = summarize(rows)
    write_csv(OUTPUT_DIR / "noisy_backend_details.csv", rows)
    write_csv(OUTPUT_DIR / "noisy_backend_summary.csv", summaries)

    configs = [config["name"] for config in CONFIGS]
    profile_names = [profile.name for profile in PROFILES if profile.name != "ideal_noiseless"]
    lookup = {(row["config"], row["profile"]): row for row in summaries}

    svg_grouped_bars(
        FIGURES_DIR / "noise_best_degradation.svg",
        "Best-shot Degradation under Fake Backend Noise",
        configs,
        {
            profile: [
                float(lookup[(config, profile)]["best_degradation_mean_pct"] or 0.0)
                for config in configs
            ]
            for profile in profile_names
        },
        "Best degradation (%)",
    )
    svg_grouped_bars(
        FIGURES_DIR / "noise_raw_degradation.svg",
        "Raw Mean Degradation under Fake Backend Noise",
        configs,
        {
            profile: [
                float(lookup[(config, profile)]["raw_degradation_mean_pct"] or 0.0)
                for config in configs
            ]
            for profile in profile_names
        },
        "Raw degradation (%)",
    )
    svg_grouped_bars(
        FIGURES_DIR / "noise_ideal_match_rate.svg",
        "Best-shot Ideal Match Rate",
        configs,
        {
            profile: [
                100.0 * float(lookup[(config, profile)]["best_shot_ideal_match_rate"] or 0.0)
                for config in configs
            ]
            for profile in profile_names
        },
        "Ideal match (%)",
    )

    print(f"Saved noisy backend outputs in {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
