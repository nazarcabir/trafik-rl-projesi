"""
Baseline ve PPO RL Değerlendirme & Karşılaştırma Modülü (evaluation/evaluate.py).

Aynı kavşak, aynı trafik talebi, aynı seed ve aynı metrik hesaplayıcı ile:
  1. Ana demo karşılaştırmasını (bağımsız ana seed, asymmetric_main) yürütür,
     outputs/results/comparison_results.json ve .csv dosyalarına kaydeder.
  2. Çoklu seed tekrarlı testlerini (config.yaml) çalıştırır,
     ortalama ve standart sapmaları outputs/results/multi_seed_results.json'a yazar.
  3. Eğitimde doğrudan kullanılmayan 6 ek trafik senaryosunu değerlendirir,
     outputs/results/scenario_results.json'a yazar.
  4. Streamlit Dashboard canlı simülasyon modu için tekrar kullanılabilir
     `run_single_comparison()` fonksiyonunu sağlar.
"""

from __future__ import annotations

import argparse
import hashlib
import platform
from importlib.metadata import version
from contextlib import contextmanager
from copy import deepcopy
from tempfile import NamedTemporaryFile, TemporaryDirectory
import csv
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from stable_baselines3 import PPO

from env.traffic_env import TrafficSignalEnv
from evaluation.metrics import build_comparison_summary, route_sha256
from training.baseline import run_baseline
from training.config import (
    ensure_output_directories,
    generate_route_file,
    load_config,
    log_exception_turkish,
    resolve_path,
    setup_logger,
    validate_sumo_environment,
)


def run_rl_evaluation(
    model_path: Optional[str | Path] = None,
    config: Optional[Dict[str, Any]] = None,
    scenario_name: Optional[str] = None,
    seed: Optional[int] = None,
    route_file: Optional[str | Path] = None,
    duration: Optional[int] = None,
    record_timeseries: bool = False,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    loaded_model: Optional[PPO] = None,
) -> Dict[str, Any]:
    """
    Eğitilmiş PPO modelini sabit ağırlıklarla (deterministic=True, öğrenme kapalı)
    SUMO ortamında değerlendirir ve standart metrik sözlüğünü döndürür.
    """
    cfg = config if config is not None else load_config()
    ensure_output_directories(cfg)
    validate_sumo_environment(require_gui=False)

    logger = setup_logger("evaluate", cfg["paths"]["logs_dir"] + "/evaluation.log")
    error_log = cfg["paths"]["logs_dir"] + "/evaluation_error.log"

    used_model_path = (
        resolve_path(model_path)
        if model_path is not None
        else resolve_path(cfg["paths"]["best_model_path"])
    )
    if loaded_model is None and not used_model_path.exists():
        raise FileNotFoundError(
            f"Eğitilmiş PPO modeli bulunamadı: {used_model_path}\n"
            "Lütfen önce 'python -m training.train_rl' komutu ile modeli eğitin."
        )

    used_scenario = scenario_name or cfg["evaluation"]["main_scenario"]
    used_seed = int(cfg["simulation"]["seed"] if seed is None else seed)
    sim_duration = int(cfg["simulation"]["duration"] if duration is None else duration)

    env: Optional[TrafficSignalEnv] = None
    try:
        model = loaded_model if loaded_model is not None else PPO.load(str(used_model_path), device="cpu")
        env_config = deepcopy(cfg)
        env_config["ppo"]["include_clock"] = model.observation_space.shape == (17,)
        env = TrafficSignalEnv(
            config=env_config,
            scenario_name=used_scenario,
            seed=used_seed,
            route_file=route_file,
            duration=sim_duration,
            use_gui=False,
            randomize_traffic=False,
            record_timeseries=record_timeseries,
        )

        obs, _ = env.reset(seed=used_seed)
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(int(action))
            if progress_callback:
                sim_t = float(info.get("sim_time", 0.0))
                pct = min(1.0, sim_t / max(1.0, float(sim_duration)))
                progress_callback(pct, f"RL (PPO) simülasyonu: {int(sim_t)}/{sim_duration} sn")

        summary = env.get_episode_metrics()
        summary["model_path"] = str(used_model_path)
        summary["sumo_version"] = env._conn.getVersion()[1]
        logger.info(
            "RL değerlendirme tamamlandı | Senaryo: %s | Seed: %d | Bekleme: %.2fs | Kuyruk: %.2f | Emisyon: %.2f %s",
            used_scenario,
            used_seed,
            summary["avg_waiting_time_s"],
            summary["avg_queue_length"],
            summary["emission_value"],
            summary["emission_unit"],
        )
        return summary
    except Exception as exc:
        msg = log_exception_turkish(
            logger,
            "RL (PPO) değerlendirme simülasyonu sırasında hata oluştu.",
            exc,
            error_log_path=error_log,
        )
        raise RuntimeError(msg) from exc
    finally:
        if env is not None:
            env.close()


def run_single_comparison(
    config: Optional[Dict[str, Any]] = None,
    scenario_name: Optional[str] = None,
    seed: Optional[int] = None,
    duration: Optional[int] = None,
    model_path: Optional[str | Path] = None,
    record_timeseries: bool = True,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    loaded_model: Optional[PPO] = None,
    custom_periods: Optional[List[Dict[str, Any]]] = None,
    custom_label: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Baseline ve RL kontrolcülerini birebir aynı rota dosyası üzerinde çalıştırır
    ve karşılaştırma özetini döndürür.
    """
    cfg = config if config is not None else load_config()
    ensure_output_directories(cfg)

    used_scenario = scenario_name or cfg["evaluation"]["main_scenario"]
    used_seed = int(cfg["simulation"]["seed"] if seed is None else seed)
    sim_duration = int(cfg["simulation"]["duration"] if duration is None else duration)

    with shared_route_file(cfg, used_scenario, used_seed, sim_duration, custom_periods) as shared_route:
        return compare_on_route(
            cfg, used_scenario, used_seed, sim_duration, model_path, record_timeseries,
            progress_callback, loaded_model, custom_label, shared_route,
        )


@contextmanager
def shared_route_file(config, scenario, seed, duration, custom_periods=None):
    with TemporaryDirectory(prefix="traffic-comparison-") as directory:
        yield generate_route_file(
            config, scenario_name=scenario, seed=seed, duration_override=duration,
            output_path=Path(directory) / "demand.rou.xml", custom_periods=custom_periods,
        )


def compare_on_route(cfg, used_scenario, used_seed, sim_duration, model_path,
                     record_timeseries, progress_callback, loaded_model, custom_label, shared_route):
    def _base_cb(pct: float, msg: str) -> None:
        if progress_callback:
            progress_callback(pct * 0.5, msg)

    def _rl_cb(pct: float, msg: str) -> None:
        if progress_callback:
            progress_callback(0.5 + pct * 0.5, msg)

    baseline_res = run_baseline(
        config=cfg,
        scenario_name=used_scenario,
        seed=used_seed,
        route_file=shared_route,
        duration=sim_duration,
        save_results=False,
        record_timeseries=record_timeseries,
        progress_callback=_base_cb if progress_callback else None,
    )

    rl_res = run_rl_evaluation(
        model_path=model_path,
        config=cfg,
        scenario_name=used_scenario,
        seed=used_seed,
        route_file=shared_route,
        duration=sim_duration,
        record_timeseries=record_timeseries,
        progress_callback=_rl_cb if progress_callback else None,
        loaded_model=loaded_model,
    )

    comparison = build_comparison_summary(baseline_res, rl_res)
    scenario_meta = cfg.get("scenarios", {}).get(used_scenario, {})
    comparison["scenario_label"] = custom_label or scenario_meta.get("label", used_scenario)
    comparison["scenario_description"] = scenario_meta.get("description", "")
    comparison["route_sha256"] = route_sha256(shared_route)
    model_file = resolve_path(model_path or cfg["paths"]["best_model_path"])
    if model_file.exists():
        comparison["model_sha256"] = hashlib.sha256(model_file.read_bytes()).hexdigest()
    comparison["simulation_step_s"] = cfg["simulation"]["step_length"]
    comparison["runtime"] = {
        "python": platform.python_version(), "platform": platform.system(),
        "sumo": rl_res["sumo_version"], "traci": version("traci"),
        "stable_baselines3": version("stable-baselines3"),
    }
    return comparison


@contextmanager
def atomic_output(path: Path):
    """Publish each output file only after its writer closes successfully."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            yield temp
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def save_comparison_outputs(comparison: Dict[str, Any], config: Dict[str, Any]) -> None:
    """Ana karşılaştırma sonuçlarını JSON, CSV ve baseline_results.json olarak kaydeder."""
    comp_json_path = resolve_path(config["paths"]["comparison_results_json"])
    comp_csv_path = resolve_path(config["paths"]["comparison_results_csv"])
    base_json_path = resolve_path(config["paths"]["baseline_results_json"])

    with atomic_output(comp_json_path) as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)

    # Baseline özetini zaman serisi şişkinliği olmadan ayrıca kaydet
    base_clean = {k: v for k, v in comparison["baseline"].items() if k != "time_series"}
    with atomic_output(base_json_path) as f:
        json.dump(base_clean, f, ensure_ascii=False, indent=2)

    b = comparison["baseline"]
    r = comparison["rl"]
    imp = comparison["improvements"]
    baseline_completed = b["total_vehicles_passed"]
    rl_completed = r["total_vehicles_passed"]
    completed_delta = rl_completed - baseline_completed
    completed_pct = round(100 * completed_delta / baseline_completed, 2) if baseline_completed else None

    rows = [
        ("Ortalama Bekleme Süresi (s)", b["avg_waiting_time_s"], r["avg_waiting_time_s"], imp["avg_waiting_time_pct"]),
        ("Ortalama Kuyruk Uzunluğu (araç)", b["avg_queue_length"], r["avg_queue_length"], imp["avg_queue_length_pct"]),
        ("Emisyon değeri", b["emission_value"], r["emission_value"], imp["emission_pct"]),
        ("Emisyon birimi", b["emission_unit"], r["emission_unit"], None),
        ("CO₂ kapsamı", b.get("co2_coverage"), r.get("co2_coverage"), None),
        ("Maksimum Kuyruk Uzunluğu (araç)", b["max_queue_length"], r["max_queue_length"], imp["max_queue_length_pct"]),
        ("Ortalama Seyahat Süresi (s)", b["avg_travel_time_s"], r["avg_travel_time_s"], imp["avg_travel_time_pct"]),
        ("Simülasyona Giren Araç", b["total_vehicles_entered"], r["total_vehicles_entered"], None),
        ("Planlanan araç", b.get("total_vehicles_planned"), r.get("total_vehicles_planned"), None),
        ("Giriş bekleyen araç", b.get("vehicles_pending_entry"), r.get("vehicles_pending_entry"), None),
        ("Girdikten sonra tamamlayamayan araç", b.get("vehicles_unfinished_after_entry"), r.get("vehicles_unfinished_after_entry"), None),
        ("Tamamlama oranı (%)", b.get("completion_rate_pct"), r.get("completion_rate_pct"), None),
        ("P95 bekleme (s)", b.get("p95_waiting_time_s"), r.get("p95_waiting_time_s"), None),
        ("Rotayı Tamamlayan Araç", baseline_completed, rl_completed, completed_pct),
        ("Toplam Çarpışma", b["total_collisions"], r["total_collisions"], None),
        ("Simülasyon Süresi (s)", b["sim_duration"], r["sim_duration"], None),
        ("Seed", b["seed"], r["seed"], None),
    ]

    with atomic_output(comp_csv_path) as f:
        writer = csv.writer(f)
        writer.writerow(["Metrik", "Baseline", "RL (PPO)", "İyileşme (%)", "Mutlak Fark"])
        for name, bv, rv, iv in rows:
            writer.writerow([name, bv, rv, "N/A" if iv is None else iv,
                             completed_delta if name == "Rotayı Tamamlayan Araç" else ""])


def run_multi_seed_evaluation(
    config: Dict[str, Any],
    loaded_model: Optional[PPO] = None,
    model_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Birden fazla seed (config.yaml) üzerinde tekrarlı değerlendirme yapar."""
    seeds = [int(s) for s in config["evaluation"]["multi_seeds"]]
    main_scenario = config["evaluation"]["main_scenario"]
    per_seed: List[Dict[str, Any]] = []

    for s in seeds:
        comp = run_single_comparison(
            config=config,
            scenario_name=main_scenario,
            seed=s,
            record_timeseries=False,
            loaded_model=loaded_model,
            model_path=model_path,
        )
        per_seed.append(
            {
                "seed": s,
                "baseline_waiting_s": comp["baseline"]["avg_waiting_time_s"],
                "rl_waiting_s": comp["rl"]["avg_waiting_time_s"],
                "waiting_improvement_pct": comp["improvements"]["avg_waiting_time_pct"],
                "baseline_queue": comp["baseline"]["avg_queue_length"],
                "rl_queue": comp["rl"]["avg_queue_length"],
                "queue_improvement_pct": comp["improvements"]["avg_queue_length_pct"],
                "baseline_emission": None if comp["baseline"]["used_emission_proxy"] else comp["baseline"]["emission_value"],
                "rl_emission": None if comp["rl"]["used_emission_proxy"] else comp["rl"]["emission_value"],
                "emission_improvement_pct": None if comp["used_emission_proxy"] else comp["improvements"]["emission_pct"],
                "baseline_travel_s": comp["baseline"]["avg_travel_time_s"],
                "rl_travel_s": comp["rl"]["avg_travel_time_s"],
                "baseline_passed": comp["baseline"]["total_vehicles_passed"],
                "rl_passed": comp["rl"]["total_vehicles_passed"],
            }
        )

    def _agg(key: str) -> Dict[str, Optional[float]]:
        vals = [row[key] for row in per_seed if row[key] is not None]
        if not vals:
            return {"mean": None, "std": None}
        return {
            "mean": round(float(np.mean(vals)), 3),
            "std": round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 3),
        }

    aggregate = {
        "scenario": main_scenario,
        "seeds": seeds,
        "emission_unit": config["evaluation"].get("emission_unit", "g") + " CO₂",
        "per_seed": per_seed,
        "summary_stats": {
            "baseline_waiting_s": _agg("baseline_waiting_s"),
            "rl_waiting_s": _agg("rl_waiting_s"),
            "waiting_improvement_pct": _agg("waiting_improvement_pct"),
            "baseline_queue": _agg("baseline_queue"),
            "rl_queue": _agg("rl_queue"),
            "queue_improvement_pct": _agg("queue_improvement_pct"),
            "baseline_emission": _agg("baseline_emission"),
            "rl_emission": _agg("rl_emission"),
            "emission_improvement_pct": _agg("emission_improvement_pct"),
            "baseline_travel_s": _agg("baseline_travel_s"),
            "rl_travel_s": _agg("rl_travel_s"),
        },
    }

    out_path = resolve_path(config["paths"]["multi_seed_results_json"])
    with atomic_output(out_path) as f:
        json.dump(aggregate, f, ensure_ascii=False, indent=2)
    return aggregate


def run_extra_scenarios_evaluation(
    config: Dict[str, Any],
    loaded_model: Optional[PPO] = None,
    model_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Ek trafik senaryolarında (düşük, yoğun, KG, DB, ani artış, dalgalı) test yürütür."""
    seed = int(config["evaluation"]["main_seed"])
    scenario_names = list(config["evaluation"]["extra_scenarios"])
    results: List[Dict[str, Any]] = []

    for sc_name in scenario_names:
        comp = run_single_comparison(
            config=config,
            scenario_name=sc_name,
            seed=seed,
            record_timeseries=False,
            loaded_model=loaded_model,
            model_path=model_path,
        )
        results.append(
            {
                "scenario": sc_name,
                "label": comp["scenario_label"],
                "description": comp["scenario_description"],
                "seed": seed,
                "baseline_waiting_s": comp["baseline"]["avg_waiting_time_s"],
                "rl_waiting_s": comp["rl"]["avg_waiting_time_s"],
                "waiting_improvement_pct": comp["improvements"]["avg_waiting_time_pct"],
                "baseline_queue": comp["baseline"]["avg_queue_length"],
                "rl_queue": comp["rl"]["avg_queue_length"],
                "queue_improvement_pct": comp["improvements"]["avg_queue_length_pct"],
                "baseline_emission": None if comp["baseline"]["used_emission_proxy"] else comp["baseline"]["emission_value"],
                "rl_emission": None if comp["rl"]["used_emission_proxy"] else comp["rl"]["emission_value"],
                "emission_improvement_pct": None if comp["used_emission_proxy"] else comp["improvements"]["emission_pct"],
                "baseline_passed": comp["baseline"]["total_vehicles_passed"],
                "rl_passed": comp["rl"]["total_vehicles_passed"],
                "total_entered": comp["baseline"]["total_vehicles_entered"],
            }
        )

    payload = {
        "seed": seed,
        "emission_unit": config["evaluation"].get("emission_unit", "g") + " CO₂",
        "scenarios": results,
    }
    out_path = resolve_path(config["paths"]["scenario_results_json"])
    with atomic_output(out_path) as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def run_full_evaluation(
    include_multi_seed: bool = True,
    include_extra_scenarios: bool = True,
    model_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Ana değerlendirme + opsiyonel çoklu seed ve ek senaryo testlerini yürütür."""
    cfg = load_config()
    ensure_output_directories(cfg)
    logger = setup_logger("evaluate", cfg["paths"]["logs_dir"] + "/evaluation.log")

    used_model_path = (
        resolve_path(model_path)
        if model_path is not None
        else resolve_path(cfg["paths"]["best_model_path"])
    )
    if not used_model_path.exists():
        raise FileNotFoundError(
            f"Eğitilmiş PPO modeli bulunamadı: {used_model_path}\n"
            "Lütfen önce 'python -m training.train_rl' komutu ile modeli eğitin."
        )

    model = PPO.load(str(used_model_path), device="cpu")
    logger.info("Ana değerlendirme başlıyor (seed=%d, senaryo=%s)...", cfg["evaluation"]["main_seed"], cfg["evaluation"]["main_scenario"])

    main_comp = run_single_comparison(
        config=cfg,
        scenario_name=cfg["evaluation"]["main_scenario"],
        seed=int(cfg["evaluation"]["main_seed"]),
        model_path=used_model_path,
        record_timeseries=True,
        loaded_model=model,
    )
    save_comparison_outputs(main_comp, cfg)

    output: Dict[str, Any] = {"main": main_comp}

    if include_multi_seed:
        logger.info("Çoklu seed değerlendirmesi başlıyor: %s", cfg["evaluation"]["multi_seeds"])
        output["multi_seed"] = run_multi_seed_evaluation(cfg, loaded_model=model, model_path=used_model_path)

    if include_extra_scenarios:
        logger.info("Ek trafik senaryoları değerlendirmesi başlıyor: %s", cfg["evaluation"]["extra_scenarios"])
        output["extra_scenarios"] = run_extra_scenarios_evaluation(cfg, loaded_model=model, model_path=used_model_path)

    logger.info("Tüm değerlendirmeler tamamlandı.")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline ve PPO kontrolcülerini karşılaştırır.")
    parser.add_argument("--main-only", action="store_true", help="Yalnızca ana test karşılaştırmasını çalıştır")
    parser.add_argument("--model", type=str, default=None, help="Özel PPO model dosya yolu")
    args = parser.parse_args()

    res = run_full_evaluation(
        include_multi_seed=not args.main_only,
        include_extra_scenarios=not args.main_only,
        model_path=args.model,
    )

    main_c = res["main"]
    print(f"\n=== ANA KARŞILAŞTIRMA ÖZETİ (Seed={main_c['seed']}) ===")
    print(f"Senaryo : {main_c['scenario_label']}")
    print(f"Bekleme : Baseline={main_c['baseline']['avg_waiting_time_s']:.2f}s | RL={main_c['rl']['avg_waiting_time_s']:.2f}s | İyileşme={main_c['improvements']['avg_waiting_time_pct']}%")
    print(f"Kuyruk  : Baseline={main_c['baseline']['avg_queue_length']:.2f} | RL={main_c['rl']['avg_queue_length']:.2f} | İyileşme={main_c['improvements']['avg_queue_length_pct']}%")
    print(f"Emisyon : Baseline={main_c['baseline']['emission_value']:.2f} | RL={main_c['rl']['emission_value']:.2f} {main_c['emission_unit']} | İyileşme={main_c['improvements']['emission_pct']}%")


if __name__ == "__main__":
    main()
