"""
Merkezi Konfigürasyon Yönetimi, SUMO Doğrulama ve Trafik Rota Üretici Modülü.

Bu modül tüm proje bileşenlerinin `config.yaml` dosyasını tek merkezden
okumasını, SUMO ortamının güvenli biçimde doğrulanmasını ve tekrarlanabilir
trafik taleplerinin (`rou.xml`) üretilmesini sağlar.
"""

from __future__ import annotations

import logging
import os
import io
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional
import xml.etree.ElementTree as ET

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


class SumoEnvironmentError(RuntimeError):
    """SUMO kurulumu, SUMO_HOME veya TraCI bağlantısı sorunlarında fırlatılır."""


def get_project_root() -> Path:
    """Projenin kök dizinini döndürür."""
    return PROJECT_ROOT


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Göreli yolları proje kök dizinine göre mutlak yola çevirir."""
    path = Path(relative_or_abs)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Merkezi config.yaml dosyasını yükler ve doğrular."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Konfigürasyon dosyası bulunamadı: {path}\n"
            "Lütfen proje kök dizininde 'config.yaml' dosyasının bulunduğunu doğrulayın."
        )
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Geçersiz config.yaml formatı: {path}")
    return config


def ensure_output_directories(config: Dict[str, Any]) -> None:
    """Çıktı klasörlerinin mevcut olmasını sağlar."""
    paths_cfg = config.get("paths", {})
    dir_keys = [
        "models_dir",
        "checkpoints_dir",
        "graphs_dir",
        "gifs_dir",
        "logs_dir",
        "results_dir",
    ]
    for key in dir_keys:
        if key in paths_cfg:
            resolve_path(paths_cfg[key]).mkdir(parents=True, exist_ok=True)


def setup_logger(
    name: str,
    log_file: Optional[str | Path] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Türkçe mesajlar için standartlaştırılmış logger oluşturur."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # A redirected PowerShell console can use a code page without the subscript in CO₂.
    stream = sys.stdout
    if isinstance(stream, io.TextIOWrapper) and stream.errors == "strict":
        stream.reconfigure(errors="backslashreplace")
    stream_handler = logging.StreamHandler(stream)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = resolve_path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def log_exception_turkish(
    logger: logging.Logger,
    user_message: str,
    exc: Exception,
    error_log_path: Optional[str | Path] = None,
) -> str:
    """Kullanıcıya anlaşılır Türkçe hata mesajı döner ve teknik detayı loglar."""
    full_msg = f"{user_message}\nTeknik özet: {type(exc).__name__}: {exc}"
    logger.error(full_msg)
    tb_text = traceback.format_exc()
    if error_log_path is not None:
        err_path = resolve_path(error_log_path)
        err_path.parent.mkdir(parents=True, exist_ok=True)
        with err_path.open("a", encoding="utf-8") as f:
            f.write(f"\n{'=' * 72}\n")
            f.write(f"HATA AÇIKLAMASI: {user_message}\n")
            f.write(tb_text)
    return full_msg


def validate_sumo_environment(require_gui: bool = False) -> Dict[str, str]:
    """
    SUMO_HOME, SUMO binary'leri ve TraCI erişimini doğrular.
    Eksiklik durumunda Türkçe ve adım adım çözüm açıklaması içeren hata fırlatır.
    """
    sumo_home = os.environ.get("SUMO_HOME", "").strip()
    if not sumo_home:
        raise SumoEnvironmentError(
            "HATA: SUMO_HOME ortam değişkeni tanımlı değil!\n"
            "Neden: SUMO_HOME, Eclipse SUMO kurulum klasörünü gösteren sistem değişkenidir "
            "ve TraCI/sumolib araçlarının bulunması için gereklidir.\n"
            "Çözüm adımları (Windows):\n"
            "  1. SUMO kurulum klasörünü bulun (ör. C:\\Program Files (x86)\\SUMO).\n"
            "  2. PowerShell'de geçici ayar için: $env:SUMO_HOME = 'C:\\Program Files (x86)\\SUMO'\n"
            "  3. Kalıcı ayar için: Sistem Ortam Değişkenleri -> Yeni -> SUMO_HOME ekleyin ve terminali yeniden başlatın."
        )

    sumo_home_path = Path(sumo_home)
    tools_path = sumo_home_path / "tools"
    if not sumo_home_path.exists() or not tools_path.exists():
        raise SumoEnvironmentError(
            f"HATA: SUMO_HOME dizini veya 'tools' klasörü geçersiz: {sumo_home}\n"
            "Lütfen SUMO_HOME değişkeninin geçerli SUMO kurulum kökünü gösterdiğini doğrulayın."
        )

    tools_str = str(tools_path)
    if tools_str not in sys.path:
        sys.path.append(tools_str)

    binary_suffix = ".exe" if os.name == "nt" else ""
    preferred = sumo_home_path / "bin" / f"sumo{binary_suffix}"
    sumo_binary = str(preferred) if preferred.is_file() else shutil.which("sumo")
    if not sumo_binary or not Path(sumo_binary).exists():
        raise SumoEnvironmentError(
            "HATA: 'sumo' çalıştırılabilir dosyası bulunamadı.\n"
            "Çözüm: SUMO'nun bin klasörünü PATH ortam değişkenine ekleyin veya SUMO'yu yeniden kurun."
        )

    preferred_gui = sumo_home_path / "bin" / f"sumo-gui{binary_suffix}"
    gui_binary = str(preferred_gui) if preferred_gui.is_file() else shutil.which("sumo-gui")
    if require_gui and (not gui_binary or not Path(gui_binary).exists()):
        raise SumoEnvironmentError(
            "HATA: 'sumo-gui' çalıştırılabilir dosyası bulunamadı.\n"
            "Görsel simülasyon için SUMO GUI bileşeninin kurulu olması gerekir."
        )

    try:
        import traci  # noqa: F401
    except ImportError as exc:
        raise SumoEnvironmentError(
            "HATA: Python içinden 'traci' kütüphanesi içe aktarılamadı.\n"
            "Çözüm: Sanal ortamı (.venv) aktifleştirip 'pip install traci sumolib' komutunu çalıştırın."
        ) from exc

    return {
        "sumo_home": str(sumo_home_path),
        "tools_dir": tools_str,
        "sumo_binary": str(sumo_binary),
        "sumo_gui_binary": str(gui_binary) if gui_binary and Path(gui_binary).exists() else "",
    }


def _build_route_definitions(config: Dict[str, Any]) -> Dict[str, Dict[str, tuple[str, str]]]:
    """
    Her yaklaşım yönü için düz, sağa dönüş ve sola dönüş (giriş_kenarı, çıkış_kenarı)
    eşleştirmelerini döndürür. net.xml bağlantılarıyla birebir uyumludur.
    """
    inc = config["simulation"]["approaches"]
    out = config["simulation"]["outgoing_edges"]
    return {
        "north": {
            "straight": (inc["north"], out["south"]),
            "right": (inc["north"], out["west"]),
            "left": (inc["north"], out["east"]),
        },
        "south": {
            "straight": (inc["south"], out["north"]),
            "right": (inc["south"], out["east"]),
            "left": (inc["south"], out["west"]),
        },
        "east": {
            "straight": (inc["east"], out["west"]),
            "right": (inc["east"], out["north"]),
            "left": (inc["east"], out["south"]),
        },
        "west": {
            "straight": (inc["west"], out["east"]),
            "right": (inc["west"], out["south"]),
            "left": (inc["west"], out["north"]),
        },
    }


def generate_route_file(
    config: Dict[str, Any],
    scenario_name: str = "asymmetric_main",
    seed: Optional[int] = None,
    output_path: Optional[str | Path] = None,
    duration_override: Optional[int] = None,
    custom_periods: Optional[List[Dict[str, Any]]] = None,
) -> Path:
    """
    Belirtilen trafik senaryosu ve seed değeri için tekrarlanabilir SUMO rota
    dosyası (rou.xml) üretir.

    Baseline ve RL kontrolcüleri aynı rota dosyasını kullandığından araç geliş
    zamanları, tipleri ve dönüş yönleri birebir aynı olur.
    """
    sim_cfg = config["simulation"]
    used_seed = int(sim_cfg["seed"] if seed is None else seed)
    sim_duration = int(sim_cfg["duration"] if duration_override is None else duration_override)

    if custom_periods is not None:
        periods = custom_periods
        scenario_label = f"Özel Senaryo ({scenario_name})"
    else:
        scenarios = config.get("scenarios", {})
        if scenario_name not in scenarios:
            available = ", ".join(scenarios.keys())
            raise ValueError(
                f"Bilinmeyen trafik senaryosu: '{scenario_name}'. "
                f"Mevcut senaryolar: {available}"
            )
        scenario_cfg = scenarios[scenario_name]
        periods = scenario_cfg["periods"]
        scenario_label = scenario_cfg.get("label", scenario_name)

    out_file = (
        resolve_path(output_path)
        if output_path is not None
        else resolve_path(config["paths"]["route_file"])
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(used_seed)
    vtypes_cfg = config["vehicle_types"]
    vtype_ids = [v["id"] for v in vtypes_cfg.values()]
    vtype_probs = np.array([float(v["probability"]) for v in vtypes_cfg.values()], dtype=float)
    vtype_probs = vtype_probs / vtype_probs.sum()

    turn_cfg = config["turn_ratios"]
    turn_names = ["straight", "right", "left"]
    turn_probs = np.array(
        [float(turn_cfg["straight"]), float(turn_cfg["right"]), float(turn_cfg["left"])],
        dtype=float,
    )
    turn_probs = turn_probs / turn_probs.sum()

    route_map = _build_route_definitions(config)

    root = ET.Element(
        "routes",
        attrib={
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "xsi:noNamespaceSchemaLocation": "http://sumo.dlr.de/xsd/routes_file.xsd",
        },
    )

    # Açıklama başlığı
    comment = ET.Comment(
        f" Senaryo: {scenario_name} ({scenario_label}) | Seed: {used_seed} | Süre: {sim_duration}s "
    )
    root.append(comment)

    # Araç tipleri (HBEFA3 emisyon sınıflarıyla)
    for vcfg in vtypes_cfg.values():
        ET.SubElement(
            root,
            "vType",
            attrib={
                "id": str(vcfg["id"]),
                "accel": str(vcfg["accel"]),
                "decel": str(vcfg["decel"]),
                "sigma": str(vcfg["sigma"]),
                "length": str(vcfg["length"]),
                "minGap": str(vcfg["minGap"]),
                "maxSpeed": str(vcfg["maxSpeed"]),
                "color": str(vcfg["color"]),
                "emissionClass": str(vcfg["emissionClass"]),
            },
        )

    # Sabit rota tanımları
    for direction, turns in route_map.items():
        for turn_name, (from_edge, to_edge) in turns.items():
            ET.SubElement(
                root,
                "route",
                attrib={
                    "id": f"r_{direction}_{turn_name}",
                    "edges": f"{from_edge} {to_edge}",
                },
            )

    # Poisson geliş süreciyle deterministik araç listesi oluştur
    vehicles: List[tuple[float, str, str, str]] = []
    directions = ["north", "south", "east", "west"]

    for period in periods:
        p_begin = float(period["begin"])
        p_end = min(float(period["end"]), float(sim_duration))
        if p_begin >= sim_duration or p_end <= p_begin:
            continue

        rates_vph = period["rates_vph"]
        for direction in directions:
            rate_vph = float(rates_vph.get(direction, 0.0))
            if rate_vph <= 0.0:
                continue
            rate_vps = rate_vph / 3600.0
            t = p_begin
            while True:
                inter_arrival = float(rng.exponential(1.0 / rate_vps))
                t += inter_arrival
                if t >= p_end:
                    break
                vtype = str(rng.choice(vtype_ids, p=vtype_probs))
                turn = str(rng.choice(turn_names, p=turn_probs))
                route_id = f"r_{direction}_{turn}"
                vehicles.append((round(t, 2), direction, vtype, route_id))

    # Araçları çıkış zamanına göre sırala (SUMO gereksinimi)
    vehicles.sort(key=lambda item: item[0])

    for idx, (depart, direction, vtype, route_id) in enumerate(vehicles):
        # Şerit seçimi dönüş tipine göre güvenli başlangıç şeridiyle hizalanır
        depart_lane = "0" if route_id.endswith("_right") else ("1" if route_id.endswith("_left") else "best")
        ET.SubElement(
            root,
            "vehicle",
            attrib={
                "id": f"veh_{idx:05d}_{direction[0]}",
                "type": vtype,
                "route": route_id,
                "depart": f"{depart:.2f}",
                "departLane": depart_lane,
                "departSpeed": "max",
            },
        )

    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ")
    tree.write(out_file, encoding="utf-8", xml_declaration=True)
    return out_file


if __name__ == "__main__":
    cfg = load_config()
    ensure_output_directories(cfg)
    env_info = validate_sumo_environment(require_gui=False)
    generated = generate_route_file(
        cfg,
        scenario_name=cfg["evaluation"]["main_scenario"],
        seed=cfg["simulation"]["seed"],
    )
    print(f"SUMO doğrulandı: {env_info['sumo_binary']}")
    print(f"Ana trafik rota dosyası oluşturuldu: {generated}")
