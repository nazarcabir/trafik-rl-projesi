"""
Merkezi Metrik Hesaplama ve Karşılaştırma Modülü.

Baseline (sabit zamanlı) ve PPO (RL) kontrolcüleri için tüm trafik
performans metrikleri bu modüldeki ortak fonksiyonlar ve `TrafficMetricsCollector`
sınıfı kullanılarak birebir aynı yöntemle hesaplanır.

Emisyon Notu:
    SUMO TraCI `traci.vehicle.getCO2Emission(veh_id)` fonksiyonu anlık emisyon
    oranını mg/s (miligram/saniye) cinsinden döndürür. Toplam CO2 emisyonu
    her adımda `anlık_oran (mg/s) × adım_süresi (s)` formülüyle toplanır.
    CO2 verisine erişilemezse, açıkça etiketlenmiş vekil ölçüt
    (`duran araç sayısı × simülasyon adım süresi`, araç·s) devreye girer.
"""

from __future__ import annotations

import hashlib
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


EMISSION_PROXY_LABEL = "Emisyon yerine kullanılan vekil ölçüt (Toplam Durma Süresi - araç·s)"
SUMO_CO2_LABEL = "SUMO HBEFA3 CO₂ tahmini"
INVALID_TRACI_VALUE = -1073741824.0  # SUMO TraCI INVALID_DOUBLE_VALUE sabiti


def route_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@dataclass
class StepMetrics:
    """Tek bir simülasyon adımına (veya karar aralığına) ait anlık özet metrikler."""

    sim_time: float
    halting_vehicles: int
    waiting_time_delta: float
    co2_mg: float
    proxy_emission: float
    used_proxy: bool
    approach_queues: Dict[str, int]
    active_vehicles: int


def compute_average_waiting_time(vehicle_waiting_times: Dict[str, float]) -> float:
    """
    Simülasyona giren tüm araçların ortalama bekleme süresini (saniye) hesaplar.
    Negatif veya geçersiz değerler filtrelenir.
    """
    valid = [
        float(v)
        for v in vehicle_waiting_times.values()
        if v is not None and math.isfinite(float(v)) and float(v) >= 0.0
    ]
    if not valid:
        return 0.0
    return float(sum(valid) / len(valid))


def compute_average_queue_length(queue_series: Sequence[float]) -> float:
    """Zaman bazlı kuyruk serisinden ortalama kuyruk uzunluğunu (araç) hesaplar."""
    valid = [
        float(q)
        for q in queue_series
        if q is not None and math.isfinite(float(q)) and float(q) >= 0.0
    ]
    if not valid:
        return 0.0
    return float(sum(valid) / len(valid))


def compute_max_queue_length(queue_series: Sequence[float]) -> int:
    """Zaman bazlı kuyruk serisindeki maksimum kuyruk uzunluğunu (araç) hesaplar."""
    valid = [
        int(round(float(q)))
        for q in queue_series
        if q is not None and math.isfinite(float(q)) and float(q) >= 0.0
    ]
    if not valid:
        return 0
    return max(valid)


def compute_average_travel_time(travel_times: Sequence[float]) -> float:
    """Kavşaktan başarıyla geçen araçların ortalama seyahat süresini (saniye) hesaplar."""
    valid = [
        float(t)
        for t in travel_times
        if t is not None and math.isfinite(float(t)) and float(t) >= 0.0
    ]
    if not valid:
        return 0.0
    return float(sum(valid) / len(valid))


def compute_total_emission(
    co2_rates_mg_per_s: Sequence[float],
    step_length: float,
) -> float:
    """
    Anlık CO2 emisyon oranlarını (mg/s) adım süresiyle (s) çarparak toplam
    emisyonu mg cinsinden hesaplar.
    """
    if step_length <= 0:
        raise ValueError("step_length pozitif olmalıdır.")
    total_mg = 0.0
    for rate in co2_rates_mg_per_s:
        if rate is None:
            continue
        val = float(rate)
        if math.isfinite(val) and val >= 0.0 and val != INVALID_TRACI_VALUE:
            total_mg += val * step_length
    return total_mg


def calculate_improvement_percent(
    baseline_value: Optional[float],
    rl_value: Optional[float],
) -> Optional[float]:
    """
    Azalma yönündeki iyileşme yüzdesini hesaplar:
        Improvement (%) = ((Baseline - RL) / Baseline) × 100

    - Pozitif değer: RL daha iyi (metrik azaldı).
    - Negatif değer: RL daha kötü (metrik arttı).
    - 0.0: Eşit performans.
    - None: Baseline 0, eksik veya geçersiz (sıfıra bölme önlenir -> N/A).
    """
    if baseline_value is None or rl_value is None:
        return None
    try:
        b = float(baseline_value)
        r = float(rl_value)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(b) and math.isfinite(r)):
        return None
    if b <= 0.0 or r < 0.0:
        return None
    return ((b - r) / b) * 100.0


def format_improvement(improvement: Optional[float]) -> str:
    """İyileşme oranını okunabilir metne çevirir."""
    if improvement is None or not math.isfinite(improvement):
        return "N/A"
    sign = "+" if improvement > 0 else ""
    return f"{sign}{improvement:.2f}%"


@dataclass
class TrafficMetricsCollector:
    """
    SUMO simülasyonu boyunca adım adım metrik toplayan ortak sınıf.
    Hem Baseline hem de RL değerlendirmelerinde aynı sınıf kullanılır.
    """

    approaches: Dict[str, str]
    step_length: float = 1.0
    sim_duration: int = 1800
    seed: int = 42
    scenario_name: str = "asymmetric_main"
    emission_unit: str = "g"

    vehicle_depart_time: Dict[str, float] = field(default_factory=dict)
    vehicle_waiting_time: Dict[str, float] = field(default_factory=dict)
    completed_travel_times: List[float] = field(default_factory=list)
    queue_history: List[int] = field(default_factory=list)
    approach_queue_history: Dict[str, List[int]] = field(default_factory=dict)
    time_series: List[Dict[str, Any]] = field(default_factory=list)
    total_co2_mg: float = 0.0
    total_proxy_emission: float = 0.0
    total_entered: int = 0
    total_passed: int = 0
    total_collisions: int = 0
    co2_available_steps: int = 0
    co2_fallback_steps: int = 0
    steps_recorded: int = 0

    def __post_init__(self) -> None:
        self.approach_queue_history = {name: [] for name in self.approaches}
        self._subscriptions_ready: bool = False
        self._subscribed_vehicles: set[str] = set()

    def load_demand(self, route_path: Path) -> None:
        """Read the explicit departures generated for this simulation horizon."""
        vehicles = ET.parse(route_path).getroot().findall("vehicle")
        self.planned_departures = {
            v.attrib["id"]: float(v.attrib["depart"])
            for v in vehicles if float(v.attrib["depart"]) < self.sim_duration
        }

    def init_subscriptions(self, traci_conn: Any) -> None:
        """
        TraCI aboneliklerini (simulation + approach edges) başlatır.
        Her adımda TCP gidiş-geliş sayısını minimize ederken birebir aynı
        per-vehicle hız ve CO2 değerlerini toplar.
        """
        try:
            import traci.constants as tc

            traci_conn.simulation.subscribe(
                (
                    tc.VAR_TIME,
                    tc.VAR_DEPARTED_VEHICLES_IDS,
                    tc.VAR_ARRIVED_VEHICLES_IDS,
                    tc.VAR_COLLIDING_VEHICLES_NUMBER,
                )
            )
            for edge_id in self.approaches.values():
                traci_conn.edge.subscribe(
                    edge_id,
                    (
                        tc.LAST_STEP_VEHICLE_HALTING_NUMBER,
                        tc.LAST_STEP_VEHICLE_NUMBER,
                        tc.VAR_WAITING_TIME,
                    ),
                )
            self._subscriptions_ready = True
            self._subscribed_vehicles.clear()
        except Exception:
            self._subscriptions_ready = False

    def record_step(self, traci_conn: Any, record_timeseries: bool = False) -> StepMetrics:
        """
        Tek bir SUMO simülasyon adımının (step_length) tüm verilerini TraCI'den
        okur ve iç sayaçları günceller.
        """
        if self._subscriptions_ready:
            import traci.constants as tc

            sim_sub = traci_conn.simulation.getSubscriptionResults()
            if not sim_sub or not {tc.VAR_TIME, tc.VAR_DEPARTED_VEHICLES_IDS, tc.VAR_ARRIVED_VEHICLES_IDS} <= sim_sub.keys():
                self._subscriptions_ready = False
                return self.record_step(traci_conn, record_timeseries)
            sim_time = float(sim_sub[tc.VAR_TIME])
            departed_ids = sim_sub[tc.VAR_DEPARTED_VEHICLES_IDS]
            arrived_ids = sim_sub[tc.VAR_ARRIVED_VEHICLES_IDS]
            colliding_num = int(sim_sub.get(tc.VAR_COLLIDING_VEHICLES_NUMBER, 0))

            for vid in departed_ids:
                self.vehicle_depart_time[vid] = sim_time
                if vid not in self.vehicle_waiting_time:
                    self.vehicle_waiting_time[vid] = 0.0
                if vid not in self._subscribed_vehicles:
                    try:
                        traci_conn.vehicle.subscribe(vid, (tc.VAR_SPEED, tc.VAR_CO2EMISSION))
                    except Exception:
                        continue
                    self._subscribed_vehicles.add(vid)
            self.total_entered += len(departed_ids)

            for vid in arrived_ids:
                depart_t = self.vehicle_depart_time.get(vid)
                if depart_t is not None and sim_time >= depart_t:
                    self.completed_travel_times.append(sim_time - depart_t)
                self._subscribed_vehicles.discard(vid)
            self.total_passed += len(arrived_ids)
            self.total_collisions += colliding_num

            approach_queues: Dict[str, int] = {}
            total_approach_halting = 0
            edge_subs = traci_conn.edge.getAllSubscriptionResults()
            for name, edge_id in self.approaches.items():
                ed = edge_subs.get(edge_id, {})
                value = ed.get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER)
                if value is None:
                    value = traci_conn.edge.getLastStepHaltingNumber(edge_id)
                q = max(0, int(value))
                approach_queues[name] = q
                self.approach_queue_history[name].append(q)
                total_approach_halting += q

            self.queue_history.append(total_approach_halting)

            veh_subs = traci_conn.vehicle.getAllSubscriptionResults()
            step_waiting_delta = 0.0
            step_halting_all = 0
            step_co2_mg = 0.0
            step_co2_ok = True

            expected = self._subscribed_vehicles.union(departed_ids).difference(arrived_ids)
            if not expected.issubset(veh_subs):
                for vid in set(traci_conn.vehicle.getIDList()).difference(veh_subs):
                    speed = traci_conn.vehicle.getSpeed(vid)
                    try:
                        co2 = traci_conn.vehicle.getCO2Emission(vid)
                    except Exception:
                        co2 = INVALID_TRACI_VALUE
                    veh_subs[vid] = {tc.VAR_SPEED: speed, tc.VAR_CO2EMISSION: co2}
            active_count = len(veh_subs)

            for vid, data in veh_subs.items():
                if vid not in self.vehicle_waiting_time:
                    self.vehicle_waiting_time[vid] = 0.0
                if vid not in self.vehicle_depart_time:
                    self.vehicle_depart_time[vid] = max(0.0, sim_time - self.step_length)

                speed = data.get(tc.VAR_SPEED)
                if speed is None or not math.isfinite(speed) or speed < 0.0:
                    speed = traci_conn.vehicle.getSpeed(vid)
                if speed < 0.1:
                    self.vehicle_waiting_time[vid] += self.step_length
                    step_waiting_delta += self.step_length
                    step_halting_all += 1

                if step_co2_ok:
                    co2_rate = float(data.get(tc.VAR_CO2EMISSION, INVALID_TRACI_VALUE))
                    if not math.isfinite(co2_rate) or co2_rate < 0.0 or co2_rate == INVALID_TRACI_VALUE:
                        step_co2_ok = False
                    else:
                        step_co2_mg += co2_rate * self.step_length

            step_proxy = float(max(total_approach_halting, step_halting_all)) * self.step_length
            self.total_proxy_emission += step_proxy

            if active_count > 0:
                if step_co2_ok:
                    self.co2_available_steps += 1
                    self.total_co2_mg += step_co2_mg
                else:
                    self.co2_fallback_steps += 1
                    step_co2_mg = 0.0
            else:
                self.co2_available_steps += 1

            self.steps_recorded += 1

            if record_timeseries:
                self.time_series.append(
                    {
                        "time": sim_time,
                        "queue": total_approach_halting,
                        "waiting_delta": step_waiting_delta,
                        "co2_mg": step_co2_mg,
                        "active_vehicles": active_count,
                        **{f"queue_{k}": v for k, v in approach_queues.items()},
                    }
                )

            return StepMetrics(
                sim_time=sim_time,
                halting_vehicles=total_approach_halting,
                waiting_time_delta=step_waiting_delta,
                co2_mg=step_co2_mg,
                proxy_emission=step_proxy,
                used_proxy=not step_co2_ok,
                approach_queues=approach_queues,
                active_vehicles=active_count,
            )

        sim_time = float(traci_conn.simulation.getTime())

        # Yeni giren araçlar
        departed_ids = traci_conn.simulation.getDepartedIDList()
        for vid in departed_ids:
            self.vehicle_depart_time[vid] = sim_time
            if vid not in self.vehicle_waiting_time:
                self.vehicle_waiting_time[vid] = 0.0
        self.total_entered += len(departed_ids)

        # Kavşaktan çıkıp simülasyonu tamamlayan araçlar
        arrived_ids = traci_conn.simulation.getArrivedIDList()
        for vid in arrived_ids:
            depart_t = self.vehicle_depart_time.get(vid)
            if depart_t is not None and sim_time >= depart_t:
                self.completed_travel_times.append(sim_time - depart_t)
        self.total_passed += len(arrived_ids)

        # Çarpışma sayacı
        try:
            self.total_collisions += int(traci_conn.simulation.getCollidingVehiclesNumber())
        except Exception:
            pass

        # Yaklaşım bazlı kuyruk (duran araç sayısı)
        approach_queues: Dict[str, int] = {}
        total_approach_halting = 0
        for name, edge_id in self.approaches.items():
            q = int(traci_conn.edge.getLastStepHaltingNumber(edge_id))
            q = max(0, q)
            approach_queues[name] = q
            self.approach_queue_history[name].append(q)
            total_approach_halting += q

        self.queue_history.append(total_approach_halting)

        # Aktif araçlar üzerinden bekleme süresi ve CO2 emisyonu
        active_ids = traci_conn.vehicle.getIDList()
        step_waiting_delta = 0.0
        step_halting_all = 0
        step_co2_mg = 0.0
        step_co2_ok = True

        for vid in active_ids:
            if vid not in self.vehicle_waiting_time:
                self.vehicle_waiting_time[vid] = 0.0
            if vid not in self.vehicle_depart_time:
                self.vehicle_depart_time[vid] = max(0.0, sim_time - self.step_length)

            speed = float(traci_conn.vehicle.getSpeed(vid))
            if speed < 0.1:
                self.vehicle_waiting_time[vid] += self.step_length
                step_waiting_delta += self.step_length
                step_halting_all += 1

            # Anlık CO2 emisyon oranı (mg/s) × adım süresi (s) = mg
            if step_co2_ok:
                try:
                    co2_rate = float(traci_conn.vehicle.getCO2Emission(vid))
                    if not math.isfinite(co2_rate) or co2_rate < 0.0 or co2_rate == INVALID_TRACI_VALUE:
                        step_co2_ok = False
                    else:
                        step_co2_mg += co2_rate * self.step_length
                except Exception:
                    step_co2_ok = False

        # Vekil ölçüt: duran araç sayısı × simülasyon adım süresi (araç·s)
        step_proxy = float(max(total_approach_halting, step_halting_all)) * self.step_length
        self.total_proxy_emission += step_proxy

        if active_ids:
            if step_co2_ok:
                self.co2_available_steps += 1
                self.total_co2_mg += step_co2_mg
            else:
                self.co2_fallback_steps += 1
                step_co2_mg = 0.0
        else:
            # Hiç araç yokken sıfır emisyon normaldir
            self.co2_available_steps += 1

        self.steps_recorded += 1

        if record_timeseries:
            self.time_series.append(
                {
                    "time": sim_time,
                    "queue": total_approach_halting,
                    "waiting_delta": step_waiting_delta,
                    "co2_mg": step_co2_mg,
                    "active_vehicles": len(active_ids),
                    **{f"queue_{k}": v for k, v in approach_queues.items()},
                }
            )

        return StepMetrics(
            sim_time=sim_time,
            halting_vehicles=total_approach_halting,
            waiting_time_delta=step_waiting_delta,
            co2_mg=step_co2_mg,
            proxy_emission=step_proxy,
            used_proxy=not step_co2_ok,
            approach_queues=approach_queues,
            active_vehicles=len(active_ids),
        )

    def summarize(self, controller_name: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Simülasyon sonu standart metrik sözlüğünü üretir."""
        used_proxy = self.co2_fallback_steps > 0
        avg_waiting = compute_average_waiting_time(self.vehicle_waiting_time)
        avg_queue = compute_average_queue_length(self.queue_history)
        max_queue = compute_max_queue_length(self.queue_history)
        avg_travel = compute_average_travel_time(self.completed_travel_times)

        total_co2_mg = round(self.total_co2_mg, 2)
        total_co2_g = round(self.total_co2_mg / 1000.0, 2)

        if used_proxy:
            emission_value = round(self.total_proxy_emission, 2)
            emission_unit = "araç·s"
            emission_method = "proxy_halting_vehicle_seconds"
            emission_proxy_name = EMISSION_PROXY_LABEL
        else:
            emission_value = total_co2_g if self.emission_unit == "g" else total_co2_mg
            emission_unit = "g CO₂" if self.emission_unit == "g" else "mg CO₂"
            emission_method = "sumo_co2_hbefa3"
            emission_proxy_name = None

        per_approach_avg_queue = {
            name: round(compute_average_queue_length(series), 3)
            for name, series in self.approach_queue_history.items()
        }

        planned = getattr(self, "planned_departures", {})
        departure_delays = [
            max(0.0, actual - self.step_length - planned[vid])
            for vid, actual in self.vehicle_depart_time.items() if vid in planned
        ]
        observed_waits = sorted(self.vehicle_waiting_time.values())
        result: Dict[str, Any] = {
            "controller": controller_name,
            "scenario": self.scenario_name,
            "seed": int(self.seed),
            "sim_duration": int(self.sim_duration),
            "steps_recorded": int(self.steps_recorded),
            "avg_waiting_time_s": round(avg_waiting, 3),
            "avg_queue_length": round(avg_queue, 3),
            "max_queue_length": int(max_queue),
            "total_co2_mg": None if used_proxy else total_co2_mg,
            "total_co2_g": None if used_proxy else total_co2_g,
            "co2_partial_g": total_co2_g if used_proxy else None,
            "co2_coverage": self.co2_available_steps / self.steps_recorded if self.steps_recorded else None,
            "co2_missing_steps": self.co2_fallback_steps,
            "emission_value": emission_value,
            "emission_unit": emission_unit,
            "emission_method": emission_method,
            "used_emission_proxy": used_proxy,
            "emission_proxy_name": emission_proxy_name,
            "total_proxy_emission": round(self.total_proxy_emission, 2),
            "total_vehicles_planned": len(planned),
            "vehicles_pending_entry": max(0, len(planned) - self.total_entered),
            "vehicles_unfinished_after_entry": max(0, self.total_entered - self.total_passed),
            "completion_rate_pct": round(100.0 * self.total_passed / len(planned), 2) if planned else None,
            "mean_entry_delay_s": round(sum(departure_delays) / len(departure_delays), 3) if departure_delays else None,
            "p95_waiting_time_s": observed_waits[math.ceil(0.95 * len(observed_waits)) - 1] if observed_waits else None,
            "total_vehicles_entered": int(self.total_entered),
            "total_vehicles_passed": int(self.total_passed),
            "avg_travel_time_s": round(avg_travel, 3) if self.completed_travel_times else None,
            "total_collisions": int(self.total_collisions),
            "per_approach_avg_queue": per_approach_avg_queue,
        }
        if extra:
            result.update(extra)
        return result


def build_comparison_summary(
    baseline_metrics: Dict[str, Any],
    rl_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Baseline ve RL sonuç sözlüklerini karşılaştırarak iyileşme oranlarını hesaplar.
    CO2 ve vekil ölçüt yalnızca aynı yöntemle ölçülmüşse karşılaştırılır.
    """
    b_proxy = bool(baseline_metrics.get("used_emission_proxy", False))
    r_proxy = bool(rl_metrics.get("used_emission_proxy", False))

    if b_proxy == r_proxy and baseline_metrics.get("emission_unit") == rl_metrics.get("emission_unit"):
        emission_imp = calculate_improvement_percent(
            baseline_metrics.get("emission_value"),
            rl_metrics.get("emission_value"),
        )
        emission_comparable = True
    else:
        emission_imp = None
        emission_comparable = False

    improvements = {
        "avg_waiting_time_pct": calculate_improvement_percent(
            baseline_metrics.get("avg_waiting_time_s"),
            rl_metrics.get("avg_waiting_time_s"),
        ),
        "avg_queue_length_pct": calculate_improvement_percent(
            baseline_metrics.get("avg_queue_length"),
            rl_metrics.get("avg_queue_length"),
        ),
        "emission_pct": emission_imp,
        "avg_travel_time_pct": calculate_improvement_percent(
            baseline_metrics.get("avg_travel_time_s"),
            rl_metrics.get("avg_travel_time_s"),
        ),
        "max_queue_length_pct": calculate_improvement_percent(
            baseline_metrics.get("max_queue_length"),
            rl_metrics.get("max_queue_length"),
        ),
    }

    return {
        "scenario": baseline_metrics.get("scenario"),
        "seed": baseline_metrics.get("seed"),
        "sim_duration": baseline_metrics.get("sim_duration"),
        "emission_comparable": emission_comparable,
        "used_emission_proxy": b_proxy or r_proxy,
        "emission_unit": baseline_metrics.get("emission_unit", "g CO₂"),
        "emission_proxy_name": baseline_metrics.get("emission_proxy_name")
        or rl_metrics.get("emission_proxy_name"),
        "baseline": baseline_metrics,
        "rl": rl_metrics,
        "improvements": {
            k: (round(v, 2) if v is not None else None) for k, v in improvements.items()
        },
    }
