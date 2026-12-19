"""Independent controller comparison and validation-only fixed-time tuning."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean, stdev

from env.traffic_env import TrafficSignalEnv
from evaluation.evaluate import atomic_output, run_rl_evaluation, shared_route_file
from evaluation.metrics import route_sha256
from training.baseline import run_baseline
from training.config import load_config, resolve_path

FIXED_PLANS = ((20, 20), (30, 30), (25, 10), (30, 15), (40, 15), (45, 15), (50, 20), (60, 20))
TEST_METRICS = (
    "avg_waiting_time_s", "p95_waiting_time_s", "avg_queue_length", "max_queue_length",
    "total_co2_g", "avg_travel_time_s", "total_vehicles_planned", "total_vehicles_entered",
    "vehicles_pending_entry", "vehicles_unfinished_after_entry", "total_vehicles_passed",
    "completion_rate_pct", "total_collisions", "mean_entry_delay_s",
)


def configured_plan(config, plan):
    config = deepcopy(config)
    config["traffic_light"]["baseline"] = dict(zip(("ns_green_duration", "ew_green_duration"), plan))
    return config


def tuning_fingerprint(config):
    inputs = {key: config[key] for key in ("simulation", "traffic_light", "vehicle_types", "turn_ratios", "scenarios")}
    inputs["scenario"] = config["evaluation"]["main_scenario"]
    inputs["seeds"] = config["evaluation"]["validation_seeds"]
    inputs["network_sha256"] = hashlib.sha256(resolve_path(config["paths"]["net_file"]).read_bytes()).hexdigest()
    inputs["plans"] = FIXED_PLANS
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def tune_fixed(config):
    scenario = config["evaluation"]["main_scenario"]
    duration = config["simulation"]["duration"]
    rows = []
    for seed in config["evaluation"]["validation_seeds"]:
        with shared_route_file(config, scenario, seed, duration) as route:
            for plan in FIXED_PLANS:
                metrics = run_baseline(configured_plan(config, plan), scenario, seed, route, save_results=False)
                rows.append({"seed": seed, "plan": list(plan), "waiting_s": metrics["avg_waiting_time_s"]})
    means = [dict(plan=list(plan), mean_waiting_s=mean(
        row["waiting_s"] for row in rows if row["plan"] == list(plan)
    )) for plan in FIXED_PLANS]
    winner = min(means, key=lambda row: row["mean_waiting_s"])
    return {"selected_plan": winner["plan"], "validation_candidates": means, "runs": rows,
            "input_sha256": tuning_fingerprint(config)}


def demand_action(observation):
    """Switch when opposing stopped demand clearly exceeds the active axis."""
    axis = 0 if observation[12] > observation[13] else 1
    queues = observation[:4].reshape(2, 2).sum(axis=1)
    densities = observation[4:8].reshape(2, 2).sum(axis=1)
    score = queues + 0.25 * densities
    return int(score[1 - axis] >= score[axis] + 0.05)


def run_demand_controller(config, scenario, seed, route):
    env = TrafficSignalEnv(config=config, scenario_name=scenario, seed=seed, route_file=route)
    try:
        observation, _ = env.reset(seed=seed)
        done = False
        while not done:
            observation, _, terminated, truncated, _ = env.step(demand_action(observation))
            done = terminated or truncated
        return env.get_episode_metrics()
    finally:
        env.close()


def compare_test(config, plan, job):
    scenario, seed, models = job
    metrics = {}
    with shared_route_file(config, scenario, seed, config["simulation"]["duration"]) as route:
        metrics["fixed_30_30"] = run_baseline(configured_plan(config, (30, 30)), scenario, seed, route, save_results=False)
        metrics["fixed_tuned"] = run_baseline(configured_plan(config, plan), scenario, seed, route, save_results=False)
        metrics["demand_responsive"] = run_demand_controller(config, scenario, seed, route)
        for label, model in models.items():
            metrics[label] = run_rl_evaluation(model, config, scenario, seed, route, record_timeseries=False)
        return {
            "scenario": scenario, "seed": seed, "route_sha256": route_sha256(route),
            "controllers": {label: {key: row[key] for key in TEST_METRICS} for label, row in metrics.items()},
        }


def summarize(runs):
    return {label: {
        metric: {"mean": mean(values), "std": stdev(values) if len(values) > 1 else None, "n": len(values)}
        for metric in TEST_METRICS
        if (values := [row["controllers"][label][metric] for row in runs
                       if row["controllers"][label][metric] is not None])
    } for label in runs[0]["controllers"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune-only", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    eval_cfg = cfg["evaluation"]
    root = resolve_path(cfg["paths"]["results_dir"])
    root.mkdir(parents=True, exist_ok=True)
    tune_path = root / "fixed_tuning.json"
    tuning = json.loads(tune_path.read_text(encoding="utf8")) if tune_path.exists() else {}
    if args.tune_only or tuning.get("input_sha256") != tuning_fingerprint(cfg):
        tuning = tune_fixed(cfg)
        with atomic_output(tune_path) as output_file:
            json.dump(tuning, output_file, indent=2)
    if args.tune_only:
        return
    primary_model = resolve_path(cfg["paths"]["best_model_path"])
    models = {"initial_42": primary_model.with_name("initial_policy.zip"), "ppo_42": primary_model}
    secondary = resolve_path("outputs/runs/seed_84/models/best_model.zip")
    if secondary.exists():
        models["initial_84"] = secondary.with_name("initial_policy.zip")
        models["ppo_84"] = secondary
    primary_jobs = [(eval_cfg["main_scenario"], seed, models) for seed in eval_cfg["multi_seeds"]]
    extra_jobs = [(scenario, eval_cfg["main_seed"], models) for scenario in eval_cfg["extra_scenarios"]]
    # Each worker owns its TraCI registry and all controllers for an individual demand.
    compare = partial(compare_test, cfg, tuning["selected_plan"])
    with ProcessPoolExecutor(max_workers=4) as workers:
        results = list(workers.map(compare, primary_jobs + extra_jobs))
    primary, extra = results[:len(primary_jobs)], results[len(primary_jobs):]
    output = {
        "environment": {"python": platform.python_version(), "sumo": sumo_version()},
        "validation": tuning,
        "model_sha256": {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in models.items()},
        "main_test_runs": primary,
        "main_test_summary": summarize(primary),
        "extra_test_runs": extra,
    }
    with atomic_output(root / "controller_benchmark.json") as output_file:
        json.dump(output, output_file, indent=2)


def sumo_version():
    import subprocess
    from training.config import validate_sumo_environment
    executable = validate_sumo_environment()["sumo_binary"]
    return subprocess.check_output([executable, "--version"], text=True, encoding="utf8").splitlines()[0]


if __name__ == "__main__":
    main()
