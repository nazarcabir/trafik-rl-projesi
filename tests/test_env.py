"""
Gymnasium Trafik Ortamı Entegrasyon Testleri (tests/test_env.py).

SUMO başlatma, reset(), gözlem uzayı uyumluluğu, step(), ödül geçerliliği,
terminated/truncated tipleri, info sözlüğü, eylem uzayı, simülasyon bitişi
ve close() işlemlerini gerçek SUMO üzerinde doğrular.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from env.traffic_env import TrafficSignalEnv
from training.config import load_config


def test_traffic_env_full_lifecycle():
    cfg = load_config()
    # Hızlı doğrulama için kısa süreli (120s) gerçek SUMO testi
    env = TrafficSignalEnv(
        config=cfg,
        scenario_name=cfg["evaluation"]["main_scenario"],
        seed=42,
        duration=120,
        use_gui=False,
        randomize_traffic=False,
    )

    try:
        # Action Space doğrulaması
        assert env.action_space.n == 2
        assert env.action_space.contains(0)
        assert env.action_space.contains(1)

        # reset() doğrulaması
        obs, info = env.reset(seed=42)
        assert isinstance(obs, np.ndarray)
        assert obs.shape == env.observation_space.shape
        assert env.observation_space.contains(obs)
        assert np.all(np.isfinite(obs))
        assert isinstance(info, dict)
        assert info["sim_time"] == 0.0

        # İlk adımda faz değiştirmeye zorlasak bile min_green nedeniyle güvenlik engellemeli
        obs1, reward1, terminated, truncated, info1 = env.step(1)
        assert env.observation_space.contains(obs1)
        assert isinstance(reward1, float) and math.isfinite(reward1)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert info1["safety_override"] is True
        assert info1["switched"] is False
        assert info1["phase"] == 0

        # Simülasyonun belirlenen sürede (120s) sonsuz döngüye girmeden bitmesi
        step_count = 1
        while not (terminated or truncated):
            action = 1 if step_count % 3 == 0 else 0
            obs, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(obs)
            assert np.all(np.isfinite(obs))
            assert isinstance(reward, float) and math.isfinite(reward)
            assert isinstance(terminated, bool)
            assert isinstance(truncated, bool)
            assert isinstance(info, dict)
            step_count += 1
            assert step_count <= 50, "Simülasyon beklenenden fazla adım sürdü!"

        assert terminated is True
        assert truncated is False
        assert info["sim_time"] >= 120.0
        assert "episode_metrics" in info
        assert info["episode_metrics"]["total_collisions"] == 0
    finally:
        env.close()
        assert env._conn is None

def test_subsecond_ticks_enforce_actual_phase_seconds(tmp_path):
    cfg = load_config()
    cfg["paths"]["logs_dir"] = str(tmp_path)
    cfg["simulation"]["step_length"] = 0.5
    cfg["traffic_light"]["max_green"] = 17
    env = TrafficSignalEnv(config=cfg, duration=25)
    states = {}
    def capture(connection, time):
        states[time] = connection.trafficlight.getRedYellowGreenState(env.tls_id)

    env.frame_callback = capture
    try:
        env.reset()
        for expected in (5, 10, 15, 17):
            _, _, _, _, info = env.step(0)
            assert info["green_elapsed"] == expected
            assert info["sim_time"] == expected
        _, _, _, _, info = env.step(0)
        phases = cfg["traffic_light"]["phases"]
        assert info["switched"]
        assert info["sim_time"] == 22
        assert info["green_elapsed"] == 1
        assert states[17] == phases["ns_green"]
        assert [states[t / 2] for t in range(35, 41)] == [phases["ns_yellow"]] * 6
        assert [states[t / 2] for t in range(41, 43)] == [phases["all_red"]] * 2
        assert states[21.5] == phases["ew_green"]
    finally:
        env.close()
