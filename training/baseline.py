"""
Sabit Zamanlı Baseline Trafik Işığı Kontrolcüsü (training/baseline.py).

Klasik sabit zamanlı trafik ışığı programını SUMO üzerinde çalıştırır,
RL ajanı ile birebir aynı kavşak, trafik talebi, seed ve metrik hesaplama
fonksiyonlarını kullanarak sonuçları JSON formatında kaydeder.
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from evaluation.metrics import TrafficMetricsCollector
from training.config import (
    ensure_output_directories,
    generate_route_file,
    load_config,
    log_exception_turkish,
    resolve_path,
    setup_logger,
    validate_sumo_environment,
)


def build_baseline_phases(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Merkezi konfigürasyondan güvenli sabit zamanlı faz döngüsünü oluşturur."""
    tl_cfg = config["traffic_light"]
    phases = tl_cfg["phases"]
    base_cfg = tl_cfg["baseline"]

    ns_green = int(base_cfg["ns_green_duration"])
    ew_green = int(base_cfg["ew_green_duration"])
    yellow = int(tl_cfg["yellow_time"])
    all_red = int(tl_cfg.get("all_red_time", 0))

    schedule = [
        {"name": "NS_GREEN", "duration": ns_green, "state": phases["ns_green"]},
        {"name": "NS_YELLOW", "duration": yellow, "state": phases["ns_yellow"]},
    ]
    if all_red > 0:
        schedule.append({"name": "ALL_RED_1", "duration": all_red, "state": phases["all_red"]})
    schedule.extend(
        [
            {"name": "EW_GREEN", "duration": ew_green, "state": phases["ew_green"]},
            {"name": "EW_YELLOW", "duration": yellow, "state": phases["ew_yellow"]},
        ]
    )
    if all_red > 0:
        schedule.append({"name": "ALL_RED_2", "duration": all_red, "state": phases["all_red"]})
    return schedule


def run_baseline(
    config: Optional[Dict[str, Any]] = None,
    scenario_name: Optional[str] = None,
    seed: Optional[int] = None,
    route_file: Optional[str | Path] = None,
    duration: Optional[int] = None,
    save_results: bool = True,
    output_path: Optional[str | Path] = None,
    record_timeseries: bool = False,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    frame_callback: Optional[Callable[[Any, float], None]] = None,
) -> Dict[str, Any]:
    """
    Sabit zamanlı (fixed-time) Baseline trafik ışığı simülasyonunu yürütür.

    Returns:
        Standartlaştırılmış metrik sonuç sözlüğü.
    """
    cfg = config if config is not None else load_config()
    ensure_output_directories(cfg)
    logger = setup_logger("baseline", cfg["paths"]["logs_dir"] + "/baseline.log")
    error_log = cfg["paths"]["logs_dir"] + "/baseline_error.log"

    env_info = validate_sumo_environment(require_gui=False)
    import traci

    sim_cfg = cfg["simulation"]
    used_scenario = scenario_name or cfg["evaluation"]["main_scenario"]
    used_seed = int(sim_cfg["seed"] if seed is None else seed)
    sim_duration = int(sim_cfg["duration"] if duration is None else duration)
    step_length = float(sim_cfg["step_length"])
    tls_id = str(sim_cfg["tls_id"])
    net_file = resolve_path(cfg["paths"]["net_file"])

    if not net_file.exists():
        raise FileNotFoundError(
            f"SUMO ağ dosyası bulunamadı: {net_file}\n"
            "Önce kavşak ağ dosyasının oluşturulduğundan emin olun."
        )

    from env.traffic_env import TrafficSafetyController

    safety = TrafficSafetyController(cfg["traffic_light"], net_file, tls_id)
    temporary_route = route_file is None
    if route_file is not None:
        used_route_file = resolve_path(route_file)
    else:
        temp_route = resolve_path(cfg["paths"]["logs_dir"]) / f"route_{uuid.uuid4().hex}.rou.xml"
        used_route_file = generate_route_file(
            cfg, scenario_name=used_scenario, seed=used_seed,
            output_path=temp_route, duration_override=sim_duration,
        )

    schedule = build_baseline_phases(cfg)
    durations = [p["duration"] for p in schedule]
    if step_length <= 0 or sim_duration <= 0 or any(
        abs(value / step_length - round(value / step_length)) > 1e-8 for value in [*durations, sim_duration]
    ) or any(not safety.min_green <= p["duration"] <= safety.max_green for p in schedule if p["name"].endswith("_GREEN")):
        if temporary_route:
            used_route_file.unlink(missing_ok=True)
        raise ValueError("Sabit faz süreleri güvenlik sınırlarında ve SUMO adımına bölünebilir olmalıdır.")
    collector = TrafficMetricsCollector(
        approaches=sim_cfg["approaches"],
        step_length=step_length,
        sim_duration=sim_duration,
        seed=used_seed,
        scenario_name=used_scenario,
        emission_unit=cfg["evaluation"].get("emission_unit", "g"),
    )

    collector.load_demand(used_route_file)

    conn_label = f"baseline_{uuid.uuid4().hex[:8]}"
    sumo_cmd = [
        env_info["sumo_binary"],
        "-n",
        str(net_file),
        "-r",
        str(used_route_file),
        "--seed",
        str(used_seed),
        "--step-length",
        str(step_length),
        "--begin",
        "0",
        "--end",
        str(sim_duration),
        "--time-to-teleport",
        "-1",
        "--waiting-time-memory",
        str(sim_duration),
        "--no-step-log",
        "true",
        "--no-warnings",
        "true",
    ]

    logger.info(
        "Baseline simülasyonu başlatılıyor | Senaryo: %s | Seed: %d | Süre: %ds",
        used_scenario,
        used_seed,
        sim_duration,
    )

    conn = None
    phase_changes = 0
    last_state = None
    total_steps = int(round(sim_duration / step_length))

    try:
        traci.start(sumo_cmd, label=conn_label)
        conn = traci.getConnection(conn_label)

        # Merkezi konfigürasyondaki sabit zamanlı faz programını SUMO'ya uygula
        traci_phases = [
            traci.trafficlight.Phase(p["duration"], p["state"]) for p in schedule
        ]
        logic = traci.trafficlight.Logic(
            programID="baseline_fixed",
            type=0,
            currentPhaseIndex=0,
            phases=traci_phases,
        )
        conn.trafficlight.setProgramLogic(tls_id, logic)
        conn.trafficlight.setProgram(tls_id, "baseline_fixed")
        collector.init_subscriptions(conn)
        last_state = schedule[0]["state"]

        for step_idx in range(total_steps):
            conn.simulationStep()
            metrics = collector.record_step(conn, record_timeseries=record_timeseries)
            if frame_callback is not None:
                frame_callback(conn, metrics.sim_time)

            current_state = conn.trafficlight.getRedYellowGreenState(tls_id)
            if ("G" in current_state or "g" in current_state) and current_state != last_state:
                phase_changes += 1
            last_state = current_state

            if progress_callback and (step_idx % 30 == 0 or step_idx == total_steps - 1):
                pct = (step_idx + 1) / max(1, total_steps)
                progress_callback(pct, f"Sabit kontrol: {(step_idx + 1) * step_length:g}/{sim_duration} sn")

        extra_info: Dict[str, Any] = {
            "phase_changes": phase_changes,
            "baseline_schedule": schedule,
            "cycle_length_s": sum(p["duration"] for p in schedule),
        }
        if record_timeseries:
            extra_info["time_series"] = collector.time_series

        summary = collector.summarize(controller_name="Baseline (Sabit Zamanlı)", extra=extra_info)

        if save_results:
            target = (
                resolve_path(output_path)
                if output_path is not None
                else resolve_path(cfg["paths"]["baseline_results_json"])
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            logger.info("Baseline sonuçları kaydedildi: %s", target)

        logger.info(
            "Baseline tamamlandı | Ort. Bekleme: %.2fs | Ort. Kuyruk: %.2f araç | Emisyon: %.2f %s | Rotayı tamamlayan: %d/%d",
            summary["avg_waiting_time_s"],
            summary["avg_queue_length"],
            summary["emission_value"],
            summary["emission_unit"],
            summary["total_vehicles_passed"],
            summary["total_vehicles_entered"],
        )
        return summary

    except Exception as exc:
        msg = log_exception_turkish(
            logger,
            "Baseline (sabit zamanlı) SUMO simülasyonu sırasında hata oluştu.",
            exc,
            error_log_path=error_log,
        )
        raise RuntimeError(msg) from exc
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        if temporary_route:
            used_route_file.unlink(missing_ok=True)



def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sabit zamanlı Baseline trafik ışığı kontrolcüsünü çalıştırır."
    )
    parser.add_argument("--scenario", type=str, default=None, help="Trafik senaryosu adı")
    parser.add_argument("--seed", type=int, default=None, help="Rastgelelik seed değeri")
    parser.add_argument("--duration", type=int, default=None, help="Simülasyon süresi (saniye)")
    args = parser.parse_args()

    result = run_baseline(
        scenario_name=args.scenario,
        seed=args.seed,
        duration=args.duration,
        save_results=True,
    )
    print("\n=== BASELINE (SABİT ZAMANLI) SONUÇ ÖZETİ ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
