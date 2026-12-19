"""
Gymnasium Standartlarına Uygun Özel SUMO Trafik Işığı Ortamı (env/traffic_env.py).

Bu modül iki ana bileşenden oluşur:
1. TrafficSafetyController:
   - Çakışan araç hareketlerine aynı anda yeşil verilmesini engeller.
   - Minimum yeşil süresi (min_green = 10s), sarı geçiş süresi (yellow_time = 3s),
     tüm kırmızı boşaltma süresi (all_red_time = 1s) ve maksimum yeşil süresini
     (max_green) zorunlu olarak uygular.
   - Faz değişim geçmişini denetlenebilir biçimde kayıt altına alır.
2. TrafficSignalEnv(gym.Env):
   - Stable-Baselines3 PPO ile tam uyumlu Gymnasium ortamıdır.
   - Gözlem uzayı (16 boyut, [0, 1] normalize): 4 yaklaşım kuyruğu, 4 yaklaşım
     araç yoğunluğu, 4 yaklaşım bekleme yoğunluğu, 2 boyutlu one-hot faz,
     geçen yeşil süresi oranı ve min_green tamamlanma bayrağı.
   - Eylem uzayı: Discrete(2) -> 0: Mevcut fazı koru, 1: Sonraki güvenli faza geç.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import gymnasium as gym
from gymnasium import spaces
import numpy as np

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
from training.reward import TrafficRewardCalculator


# net.xml üzerindeki 16 bağlantının yön grupları:
# Kuzey (0..3) & Güney (8..11) <-> Doğu (4..7) & Batı (12..15) birbirleriyle dik çakışır.
NS_LINK_INDICES = {0, 1, 2, 3, 8, 9, 10, 11}
EW_LINK_INDICES = {4, 5, 6, 7, 12, 13, 14, 15}
GREEN_CHARS = {"G", "g"}


def is_phase_state_safe(state: str, net_file: Optional[Path] = None, tls_id: str = "A0") -> Tuple[bool, str]:
    """
    Verilen SUMO trafik ışığı durum dizgesinin (örn. 'GGGgrrrrGGGgrrrr')
    çakışan dik akımlara aynı anda yeşil vermediğini doğrular.
    net_file sağlanırsa bağlantı uzunluğunu XML üzerinden de kontrol eder.
    """
    if not state or not isinstance(state, str):
        return False, "Faz durum dizgesi boş veya geçersiz."

    allowed_chars = {"G", "g", "y", "r", "s", "u", "o", "O"}
    if any(ch not in allowed_chars for ch in state):
        return False, f"Faz dizgesinde geçersiz karakter var: {state}"

    if len(state) != 16:
        return False, f"Beklenen bağlantı sayısı 16, alınan: {len(state)}"

    ns_has_green = any(state[idx] in GREEN_CHARS for idx in NS_LINK_INDICES)
    ew_has_green = any(state[idx] in GREEN_CHARS for idx in EW_LINK_INDICES)
    if ns_has_green and ew_has_green:
        return False, (
            f"GÜVENLİK İHLALİ: Çakışan Kuzey-Güney ve Doğu-Batı akımlarına "
            f"aynı anda yeşil verilemez! Durum: {state}"
        )

    # İsteğe bağlı: net.xml içindeki öncelikli (G) çakışma matrisini (foes) doğrula
    if net_file is not None:
        try:
            tree = ET.parse(net_file)
            root = tree.getroot()
            for junction in root.findall("junction"):
                if junction.attrib.get("id") == tls_id:
                    requests = junction.findall("request")
                    if len(requests) != len(state):
                        return False, "net.xml request sayısı faz uzunluğuyla uyuşmuyor."
                    # İki bağlantı aynı anda öncelikli 'G' olup birbirinin 'foes' listesinde olamaz
                    for req in requests:
                        idx = int(req.attrib["index"])
                        if state[idx] != "G":
                            continue
                        foes_bits = req.attrib["foes"][::-1]  # Sağdan sola index 0..15
                        for other_idx, bit in enumerate(foes_bits):
                            if bit == "1" and state[other_idx] == "G":
                                return False, (
                                    f"GÜVENLİK İHLALİ (net.xml): {idx} ve {other_idx} "
                                    f"çakışan bağlantıları aynı anda öncelikli yeşil ('G') olamaz."
                                )
                    break
            else:
                return False, f"Kavşak çakışma matrisi bulunamadı: {tls_id}"
        except Exception as exc:
            return False, f"net.xml güvenlik doğrulaması başarısız: {exc}"

    return True, "Güvenli faz"


@dataclass
class PhaseTransitionPlan:
    """Güvenlik katmanının onayladığı tek bir karar adımındaki faz geçiş planı."""

    switched: bool
    safety_override: bool
    reason: str
    yellow_state: Optional[str]
    yellow_steps: int
    all_red_state: Optional[str]
    all_red_steps: int
    target_green_phase: int
    target_green_state: str


class TrafficSafetyController:
    """
    Ajan eylemlerini trafik ışığı güvenlik kurallarına göre denetleyen katman.

    Güvenli faz sırası:
        Faz 0 (NS_GREEN) -> NS_YELLOW (3s) -> ALL_RED (1s) -> Faz 1 (EW_GREEN)
        Faz 1 (EW_GREEN) -> EW_YELLOW (3s) -> ALL_RED (1s) -> Faz 0 (NS_GREEN)
    """

    def __init__(self, tl_config: Dict[str, Any], net_file: Optional[Path] = None, tls_id: str = "A0") -> None:
        self.min_green = int(tl_config["min_green"])
        self.max_green = int(tl_config.get("max_green", 90))
        self.yellow_time = int(tl_config["yellow_time"])
        self.all_red_time = int(tl_config.get("all_red_time", 1))

        if not 1 <= self.min_green <= self.max_green:
            raise ValueError("Yeşil süreleri 1 <= min_green <= max_green koşulunu sağlamalıdır.")
        if self.yellow_time < 1:
            raise ValueError("yellow_time en az 1 saniye olmalıdır.")
        if self.all_red_time < 1:
            raise ValueError("all_red_time en az 1 saniye olmalıdır.")

        phases_cfg = tl_config["phases"]
        self.green_states: List[str] = [phases_cfg["ns_green"], phases_cfg["ew_green"]]
        self.yellow_states: List[str] = [phases_cfg["ns_yellow"], phases_cfg["ew_yellow"]]
        self.all_red_state: str = phases_cfg["all_red"]

        # Tüm fazları başlangıçta güvenlik testinden geçir
        for label, st in [
            ("ns_green", self.green_states[0]),
            ("ew_green", self.green_states[1]),
            ("ns_yellow", self.yellow_states[0]),
            ("ew_yellow", self.yellow_states[1]),
            ("all_red", self.all_red_state),
        ]:
            ok, msg = is_phase_state_safe(st, net_file=net_file, tls_id=tls_id)
            if not ok:
                raise ValueError(f"Güvenli olmayan faz tanımı ({label}): {msg}")

        if set(self.all_red_state) != {"r"}:
            raise ValueError("Tüm kırmızı fazı yalnızca kırmızı bağlantılar içermelidir.")
        for green, yellow, active in zip(self.green_states, self.yellow_states, (NS_LINK_INDICES, EW_LINK_INDICES)):
            if any(ch not in "Ggr" for ch in green) or not any(ch in GREEN_CHARS for ch in green):
                raise ValueError("Yeşil faz en az bir açık bağlantı içermelidir.")
            if any(ch in GREEN_CHARS and i not in active for i, ch in enumerate(green)):
                raise ValueError("Yeşil faz yanlış yönü açıyor.")
            if yellow != "".join("y" if ch in GREEN_CHARS else "r" for ch in green):
                raise ValueError("Sarı faz, kapanan yeşil bağlantılarla eşleşmelidir.")

        self.current_phase: int = 0
        self.green_elapsed: int = 0
        self.phase_history: List[Dict[str, Any]] = []
        self.total_switches: int = 0
        self.total_safety_overrides: int = 0

    def reset(self) -> None:
        self.current_phase = 0
        self.green_elapsed = 0
        self.total_switches = 0
        self.total_safety_overrides = 0
        self.phase_history = [
            {
                "time": 0.0,
                "phase": 0,
                "state": self.green_states[0],
                "event": "INIT_NS_GREEN",
            }
        ]

    @property
    def current_green_state(self) -> str:
        return self.green_states[self.current_phase]

    def can_switch(self) -> bool:
        return self.green_elapsed >= self.min_green

    def validate_action(self, action: Any) -> int:
        """Geçersiz eylem değerlerini reddeder."""
        if isinstance(action, np.ndarray):
            if action.size != 1:
                raise ValueError(f"Geçersiz eylem boyutu: {action.shape}")
            action = action.item()
            if not isinstance(action, (int, np.integer)):
                raise ValueError("Eylem bir tamsayı olmalıdır.")
            action = int(action)
        elif isinstance(action, (int, np.integer)):
            action = int(action)
        else:
            raise ValueError(f"Geçersiz eylem tipi: {type(action).__name__}")

        if action not in (0, 1):
            raise ValueError(
                f"Geçersiz eylem değeri: {action}. İzin verilen eylemler: 0 (koru) veya 1 (geçiş yap)."
            )
        return action

    def plan_action(self, action: Any, sim_time: float) -> PhaseTransitionPlan:
        """
        Ajan eylemini güvenlik kurallarına göre değerlendirir ve uygulanacak
        faz geçiş planını döndürür.
        """
        act = self.validate_action(action)

        # Adalet / kilitlenme koruması: max_green aşıldıysa güvenli geçiş zorunlu
        if act == 0 and self.green_elapsed >= self.max_green:
            next_phase = 1 - self.current_phase
            self.total_switches += 1
            self.total_safety_overrides += 1
            plan = PhaseTransitionPlan(
                switched=True,
                safety_override=True,
                reason=f"max_green ({self.max_green}s) aşıldığı için zorunlu güvenli faz geçişi",
                yellow_state=self.yellow_states[self.current_phase],
                yellow_steps=self.yellow_time,
                all_red_state=self.all_red_state if self.all_red_time > 0 else None,
                all_red_steps=self.all_red_time,
                target_green_phase=next_phase,
                target_green_state=self.green_states[next_phase],
            )
            self._record_transition(sim_time, plan)
            self.current_phase = next_phase
            self.green_elapsed = 0
            return plan

        # Ajan faz değiştirmek istiyor (act == 1)
        if act == 1:
            if not self.can_switch():
                # Güvenlik kuralı: min_green dolmadan faz değiştirilemez!
                self.total_safety_overrides += 1
                return PhaseTransitionPlan(
                    switched=False,
                    safety_override=True,
                    reason=(
                        f"min_green ({self.min_green}s) tamamlanmadı "
                        f"(geçen: {self.green_elapsed}s); mevcut faz korundu"
                    ),
                    yellow_state=None,
                    yellow_steps=0,
                    all_red_state=None,
                    all_red_steps=0,
                    target_green_phase=self.current_phase,
                    target_green_state=self.green_states[self.current_phase],
                )

            next_phase = 1 - self.current_phase
            self.total_switches += 1
            plan = PhaseTransitionPlan(
                switched=True,
                safety_override=False,
                reason="Güvenli faz geçişi onaylandı",
                yellow_state=self.yellow_states[self.current_phase],
                yellow_steps=self.yellow_time,
                all_red_state=self.all_red_state if self.all_red_time > 0 else None,
                all_red_steps=self.all_red_time,
                target_green_phase=next_phase,
                target_green_state=self.green_states[next_phase],
            )
            self._record_transition(sim_time, plan)
            self.current_phase = next_phase
            self.green_elapsed = 0
            return plan

        # Ajan mevcut fazı korumak istiyor (act == 0)
        return PhaseTransitionPlan(
            switched=False,
            safety_override=False,
            reason="Mevcut yeşil faz korundu",
            yellow_state=None,
            yellow_steps=0,
            all_red_state=None,
            all_red_steps=0,
            target_green_phase=self.current_phase,
            target_green_state=self.green_states[self.current_phase],
        )

    def advance_green_time(self, seconds: float) -> None:
        self.green_elapsed = round(self.green_elapsed + seconds, 9)

    def _record_transition(self, sim_time: float, plan: PhaseTransitionPlan) -> None:
        self.phase_history.append(
            {
                "time": float(sim_time),
                "from_phase": self.current_phase,
                "to_phase": plan.target_green_phase,
                "yellow_state": plan.yellow_state,
                "yellow_duration": plan.yellow_steps,
                "all_red_duration": plan.all_red_steps,
                "target_state": plan.target_green_state,
                "reason": plan.reason,
            }
        )


class TrafficSignalEnv(gym.Env):
    """
    SUMO + TraCI tabanlı Gymnasium akıllı kavşak kontrol ortamı.
    """

    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        scenario_name: Optional[str] = None,
        seed: Optional[int] = None,
        route_file: Optional[str | Path] = None,
        duration: Optional[int] = None,
        use_gui: bool = False,
        randomize_traffic: bool = False,
        record_timeseries: bool = False,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()

        self.config = config if config is not None else load_config()
        ensure_output_directories(self.config)
        self.logger = setup_logger("traffic_env", self.config["paths"]["logs_dir"] + "/env.log")
        self.error_log = self.config["paths"]["logs_dir"] + "/env_error.log"

        self.render_mode = render_mode
        self.use_gui = bool(use_gui or render_mode == "human")
        self.env_info = validate_sumo_environment(require_gui=self.use_gui)

        sim_cfg = self.config["simulation"]
        self.scenario_name = scenario_name or self.config["evaluation"]["main_scenario"]
        self.base_seed = int(sim_cfg["seed"] if seed is None else seed)
        self.current_seed = self.base_seed
        self.sim_duration = int(sim_cfg["duration"] if duration is None else duration)
        self.step_length = float(sim_cfg["step_length"])
        self.decision_interval = int(sim_cfg["decision_interval"])
        self.tls_id = str(sim_cfg["tls_id"])
        self.approaches: Dict[str, str] = dict(sim_cfg["approaches"])
        self.approach_order: List[str] = ["north", "south", "east", "west"]
        self.approach_capacity: float = 40.0  # 2 şerit × ~190m için normalizasyon kapasitesi

        self.net_file = resolve_path(self.config["paths"]["net_file"])
        if not self.net_file.exists():
            raise FileNotFoundError(f"SUMO ağ dosyası bulunamadı: {self.net_file}")

        self.fixed_route_file = resolve_path(route_file) if route_file is not None else None
        self.randomize_traffic = bool(randomize_traffic)
        self.record_timeseries = bool(record_timeseries)
        self.include_clock = bool(self.config["ppo"].get("include_clock", False))

        # Güvenlik katmanı ve ödül hesaplayıcı
        self.safety = TrafficSafetyController(self.config["traffic_light"], net_file=self.net_file, tls_id=self.tls_id)
        timing = (self.sim_duration, self.decision_interval, self.safety.min_green,
                  self.safety.max_green, self.safety.yellow_time, self.safety.all_red_time)
        if not 0 < self.step_length <= self.decision_interval or any(
            abs(seconds / self.step_length - round(seconds / self.step_length)) > 1e-8 for seconds in timing
        ) or self.sim_duration <= 0 or self.decision_interval <= self.safety.yellow_time + self.safety.all_red_time:
            raise ValueError("Süreler pozitif ve SUMO adımına tam bölünebilir olmalı; karar aralığı geçişten uzun olmalı.")
        self.reward_calc = TrafficRewardCalculator(self.config["reward"])

        # Gymnasium gözlem ve eylem uzayları
        # 16 özellik: [4 kuyruk, 4 yoğunluk, 4 bekleme, 2 faz one-hot, 1 yeşil oran, 1 min_green bayrağı]
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(17 if self.include_clock else 16,),
            dtype=np.float32,
        )
        # 0: Mevcut fazı koru | 1: İzin verilen sonraki güvenli faza geç
        self.action_space = spaces.Discrete(2)

        self.frame_callback = None
        self._conn: Any = None
        self._conn_label: Optional[str] = None
        self._sim_time: float = 0.0
        self._episode_count: int = 0
        self._episode_reward: float = 0.0
        self._episode_steps: int = 0
        self._collector: Optional[TrafficMetricsCollector] = None
        self._temp_route_path: Optional[Path] = None
        self._rng = np.random.default_rng(self.base_seed)

    def _prepare_route_file(self) -> Path:
        """Bölüm için kullanılacak rota dosyasını belirler veya üretir."""
        if self.fixed_route_file is not None:
            return self.fixed_route_file

        if self.randomize_traffic:
            # Eğitim genellemesi: yön yoğunluklarını makul aralıkta çeşitlendir
            ep_seed = int(self._rng.integers(1000000, 2000000))
            self.current_seed = ep_seed
            self._collector.seed = ep_seed
            temp_path = resolve_path(self.config["paths"]["logs_dir"]) / f"train_ep_{uuid.uuid4().hex[:8]}.rou.xml"
            self._temp_route_path = temp_path

            # %50 ana asimetrik dağılım (farklı seed), %50 dengeli/ters/dalgalı varyasyon
            mode = int(self._rng.integers(0, 4))
            if mode in (0, 1):
                scale = float(self._rng.uniform(0.85, 1.15))
                base_periods = self.config["scenarios"]["asymmetric_main"]["periods"]
                periods = [
                    {
                        "begin": p["begin"],
                        "end": p["end"],
                        "rates_vph": {k: round(v * scale, 1) for k, v in p["rates_vph"].items()},
                    }
                    for p in base_periods
                ]
            elif mode == 2:
                # Ters asimetrik (Doğu-Batı yoğun) genelleme desteği
                periods = [
                    {
                        "begin": 0,
                        "end": 900,
                        "rates_vph": {
                            "north": float(self._rng.uniform(160, 320)),
                            "south": float(self._rng.uniform(160, 320)),
                            "east": float(self._rng.uniform(650, 950)),
                            "west": float(self._rng.uniform(600, 900)),
                        },
                    },
                    {
                        "begin": 900,
                        "end": self.sim_duration,
                        "rates_vph": {
                            "north": float(self._rng.uniform(600, 920)),
                            "south": float(self._rng.uniform(550, 880)),
                            "east": float(self._rng.uniform(200, 380)),
                            "west": float(self._rng.uniform(180, 350)),
                        },
                    },
                ]
            else:
                # Dengeli orta-yüksek trafik
                ns_r = float(self._rng.uniform(550, 850))
                ew_r = float(self._rng.uniform(350, 650))
                periods = [
                    {
                        "begin": 0,
                        "end": self.sim_duration,
                        "rates_vph": {
                            "north": ns_r,
                            "south": ns_r * 0.94,
                            "east": ew_r,
                            "west": ew_r * 0.94,
                        },
                    }
                ]

            return generate_route_file(
                self.config,
                scenario_name="train_random",
                seed=ep_seed,
                output_path=temp_path,
                duration_override=self.sim_duration,
                custom_periods=periods,
            )

        temp_path = resolve_path(self.config["paths"]["logs_dir"]) / f"route_{uuid.uuid4().hex}.rou.xml"
        self._temp_route_path = temp_path
        return generate_route_file(
            self.config,
            scenario_name=self.scenario_name,
            seed=self.current_seed,
            output_path=temp_path,
            duration_override=self.sim_duration,
        )

    def _start_sumo(self, route_path: Path) -> None:
        import traci

        binary = self.env_info["sumo_gui_binary"] if self.use_gui else self.env_info["sumo_binary"]
        self._conn_label = f"rl_env_{uuid.uuid4().hex[:8]}"
        sumo_cmd = [
            binary,
            "-n",
            str(self.net_file),
            "-r",
            str(route_path),
            "--seed",
            str(self.current_seed),
            "--step-length",
            str(self.step_length),
            "--begin",
            "0",
            "--end",
            str(self.sim_duration),
            "--time-to-teleport",
            "-1",
            "--waiting-time-memory",
            str(self.sim_duration),
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
        ]
        if self.use_gui:
            sumo_cmd.extend(["--start", "true", "--quit-on-end", "true"])

        traci.start(sumo_cmd, label=self._conn_label)
        self._conn = traci.getConnection(self._conn_label)

    def _get_observation(self) -> np.ndarray:
        """Mevcut SUMO durumundan 16 boyutlu normalize gözlem vektörünü üretir."""
        import traci.constants as tc

        queues: List[float] = []
        densities: List[float] = []
        waitings: List[float] = []

        edge_subs = self._conn.edge.getAllSubscriptionResults() if self._conn is not None else {}

        for name in self.approach_order:
            edge_id = self.approaches[name]
            sub = edge_subs.get(edge_id)
            if sub:
                halting = float(sub.get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0.0))
                veh_count = float(sub.get(tc.LAST_STEP_VEHICLE_NUMBER, 0.0))
                waiting_s = float(sub.get(tc.VAR_WAITING_TIME, 0.0))
            else:
                halting = float(self._conn.edge.getLastStepHaltingNumber(edge_id))
                veh_count = float(self._conn.edge.getLastStepVehicleNumber(edge_id))
                waiting_s = float(self._conn.edge.getWaitingTime(edge_id))

            queues.append(min(1.0, max(0.0, halting / self.approach_capacity)))
            densities.append(min(1.0, max(0.0, veh_count / self.approach_capacity)))
            waitings.append(min(1.0, max(0.0, waiting_s / 600.0)))

        phase_oh = [1.0, 0.0] if self.safety.current_phase == 0 else [0.0, 1.0]
        green_ratio = min(1.0, max(0.0, self.safety.green_elapsed / float(self.safety.max_green)))
        can_switch_flag = 1.0 if self.safety.can_switch() else 0.0

        obs = np.array(
            queues + densities + waitings + phase_oh + [green_ratio, can_switch_flag],
            dtype=np.float32,
        )
        if self.include_clock:
            obs = np.append(obs, np.float32(1.0 - self._sim_time / self.sim_duration))
        return np.clip(obs, 0.0, 1.0)

    def _step_sumo_ticks(self, num_ticks: int, light_state: str) -> Tuple[List[float], List[float], List[float], bool]:
        """
        Belirtilen trafik ışığı durumunu uygular ve simülasyonu en fazla
        `num_ticks` adım (sim_duration sınırını aşmadan) ilerletir.
        """
        import traci.constants as tc

        waiting_samples: List[float] = []
        queue_samples: List[float] = []
        emission_samples: List[float] = []
        used_proxy_any = False

        if num_ticks <= 0 or self._sim_time >= self.sim_duration:
            return waiting_samples, queue_samples, emission_samples, used_proxy_any

        self._conn.trafficlight.setRedYellowGreenState(self.tls_id, light_state)

        for _ in range(num_ticks):
            if self._sim_time >= self.sim_duration:
                break
            self._conn.simulationStep()
            self._sim_time = float(self._conn.simulation.getTime())

            step_m = self._collector.record_step(
                self._conn, record_timeseries=self.record_timeseries
            )

            if self.frame_callback is not None:
                self.frame_callback(self._conn, self._sim_time)

            edge_subs = self._conn.edge.getAllSubscriptionResults()
            if edge_subs:
                approach_wait = sum(
                    float(edge_subs.get(edge_id, {}).get(tc.VAR_WAITING_TIME, 0.0))
                    for edge_id in self.approaches.values()
                )
            else:
                approach_wait = sum(
                    float(self._conn.edge.getWaitingTime(edge_id))
                    for edge_id in self.approaches.values()
                )
            waiting_samples.append(approach_wait)
            queue_samples.append(float(step_m.halting_vehicles))
            if step_m.used_proxy:
                used_proxy_any = True
                emission_samples.append(step_m.proxy_emission / self.step_length / self.reward_calc.proxy_emission_scale)
            else:
                emission_samples.append(step_m.co2_mg / self.step_length / self.reward_calc.emission_scale)

        return waiting_samples, queue_samples, emission_samples, used_proxy_any

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        self._close_connection()
        self._cleanup_temp_route()

        if seed is not None:
            self.current_seed = int(seed)
            self._rng = np.random.default_rng(self.current_seed)
        else:
            self.current_seed = self.base_seed

        self._episode_count += 1
        self._sim_time = 0.0
        self._episode_reward = 0.0
        self._episode_steps = 0

        self.safety.reset()
        self._collector = TrafficMetricsCollector(
            approaches=self.approaches,
            step_length=self.step_length,
            sim_duration=self.sim_duration,
            seed=self.current_seed,
            scenario_name=self.scenario_name,
            emission_unit=self.config["evaluation"].get("emission_unit", "g"),
        )

        try:
            route_path = self._prepare_route_file()
            self._start_sumo(route_path)
            self._conn.trafficlight.setRedYellowGreenState(
                self.tls_id, self.safety.current_green_state
            )
            self._collector.init_subscriptions(self._conn)
            self._collector.load_demand(route_path)
            obs = self._get_observation()
            info = {
                "sim_time": self._sim_time,
                "phase": self.safety.current_phase,
                "light_state": self.safety.current_green_state,
                "seed": self.current_seed,
                "scenario": self.scenario_name,
            }
            return obs, info
        except Exception as exc:
            self._close_connection()
            self._cleanup_temp_route()
            msg = log_exception_turkish(
                self.logger,
                "RL ortamı reset() sırasında SUMO başlatılamadı.",
                exc,
                error_log_path=self.error_log,
            )
            raise RuntimeError(msg) from exc

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self._conn is None or self._collector is None:
            raise RuntimeError("Ortam başlatılmadan step() çağrıldı. Önce reset() çağırın.")

        # Ajan eylemini güvenlik katmanından geçir
        plan = self.safety.plan_action(action, sim_time=self._sim_time)

        all_wait: List[float] = []
        all_queue: List[float] = []
        all_emis: List[float] = []
        used_proxy = False
        step_start = self._sim_time

        try:
            # 1. Faz değişimi varsa önce sarı ışık (3s)
            if plan.switched and plan.yellow_state and plan.yellow_steps > 0:
                w, q, e, p = self._step_sumo_ticks(round(plan.yellow_steps / self.step_length), plan.yellow_state)
                all_wait.extend(w)
                all_queue.extend(q)
                all_emis.extend(e)
                used_proxy = used_proxy or p

            # 2. Tüm kırmızı boşaltma aşaması (1s)
            if plan.switched and plan.all_red_state and plan.all_red_steps > 0:
                w, q, e, p = self._step_sumo_ticks(round(plan.all_red_steps / self.step_length), plan.all_red_state)
                all_wait.extend(w)
                all_queue.extend(q)
                all_emis.extend(e)
                used_proxy = used_proxy or p

            green_seconds = max(0.0, min(
                step_start + self.decision_interval - self._sim_time,
                self.safety.max_green - self.safety.green_elapsed,
                self.sim_duration - self._sim_time,
            ))
            green_ticks = round(green_seconds / self.step_length)
            w, q, e, p = self._step_sumo_ticks(green_ticks, plan.target_green_state)
            all_wait.extend(w)
            all_queue.extend(q)
            all_emis.extend(e)
            used_proxy = used_proxy or p
            self.safety.advance_green_time(len(w) * self.step_length)

            # Ortalama adım değerlerinden ödülü hesapla
            mean_wait = float(np.mean(all_wait)) if all_wait else 0.0
            mean_queue = float(np.mean(all_queue)) if all_queue else 0.0
            mean_emis = float(np.mean(all_emis)) if all_emis else 0.0

            breakdown = self.reward_calc.compute(
                waiting_time=mean_wait,
                queue_length=mean_queue,
                emission_rate=mean_emis,
                used_proxy=used_proxy,
                normalized_emission=True,
            )

            reward = float(breakdown.reward) * (self._sim_time - step_start) / self.decision_interval
            self._episode_reward += reward
            self._episode_steps += 1

            obs = self._get_observation()
            terminated = bool(self._sim_time >= self.sim_duration)
            truncated = False

            info: Dict[str, Any] = {
                "sim_time": self._sim_time,
                "phase": self.safety.current_phase,
                "light_state": self._conn.trafficlight.getRedYellowGreenState(self.tls_id),
                "green_elapsed": self.safety.green_elapsed,
                "switched": plan.switched,
                "safety_override": plan.safety_override,
                "safety_reason": plan.reason,
                "reward_breakdown": breakdown.to_dict(),
                "episode_reward": round(self._episode_reward, 4),
            }

            if terminated:
                info["episode_metrics"] = self.get_episode_metrics()

            return obs, reward, terminated, truncated, info

        except Exception as exc:
            self._close_connection()
            msg = log_exception_turkish(
                self.logger,
                "RL ortamı step() sırasında SUMO bağlantı veya simülasyon hatası oluştu.",
                exc,
                error_log_path=self.error_log,
            )
            raise RuntimeError(msg) from exc

    def get_episode_metrics(self) -> Dict[str, Any]:
        """Mevcut bölümün standartlaştırılmış metrik özetini döndürür."""
        if self._collector is None:
            return {}
        extra: Dict[str, Any] = {
            "phase_changes": self.safety.total_switches,
            "safety_overrides": self.safety.total_safety_overrides,
            "episode_reward": round(self._episode_reward, 4),
            "rl_steps": self._episode_steps,
        }
        if self.record_timeseries:
            extra["time_series"] = self._collector.time_series
        return self._collector.summarize(controller_name="RL Ajanı (PPO)", extra=extra)

    def render(self) -> None:
        return None

    def _close_connection(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
            self._conn_label = None

    def _cleanup_temp_route(self) -> None:
        if self._temp_route_path is not None and self._temp_route_path.exists():
            try:
                self._temp_route_path.unlink()
            except Exception:
                pass
            self._temp_route_path = None

    def close(self) -> None:
        self._close_connection()
        self._cleanup_temp_route()
        super().close()
