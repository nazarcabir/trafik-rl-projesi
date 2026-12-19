"""
Metrik Hesaplama Birim Testleri (tests/test_metrics.py).

Bekleme süresi, kuyruk uzunluğu, CO2 emisyonu, ortalama seyahat süresi,
iyileşme oranı, sıfıra bölme, eksik veri ve geçersiz/negatif değer
durumlarını doğrular.
"""

from __future__ import annotations

import pytest

from evaluation.metrics import (
    INVALID_TRACI_VALUE,
    build_comparison_summary,
    calculate_improvement_percent,
    compute_average_queue_length,
    compute_average_travel_time,
    compute_average_waiting_time,
    compute_max_queue_length,
    compute_total_emission,
    format_improvement,
)


def test_average_waiting_time_normal_and_invalid():
    waits = {"v1": 10.0, "v2": 20.0, "v3": 30.0}
    assert compute_average_waiting_time(waits) == pytest.approx(20.0)

    # Negatif ve None değerler filtrelenmeli
    mixed = {"v1": 10.0, "v2": -5.0, "v3": None, "v4": float("nan"), "v5": 30.0}
    assert compute_average_waiting_time(mixed) == pytest.approx(20.0)

    # Boş sözlük -> 0.0
    assert compute_average_waiting_time({}) == 0.0


def test_queue_length_average_and_max():
    series = [0, 5, 10, 15, 20]
    assert compute_average_queue_length(series) == pytest.approx(10.0)
    assert compute_max_queue_length(series) == 20

    # Eksik veya negatif değerlerin ayıklanması
    noisy = [-3, 4, None, 8, float("inf")]
    assert compute_average_queue_length(noisy) == pytest.approx(6.0)
    assert compute_max_queue_length(noisy) == 8

    assert compute_average_queue_length([]) == 0.0
    assert compute_max_queue_length([]) == 0


def test_total_emission_with_step_length():
    # 1000 mg/s ve 2000 mg/s hızları, 1.0s adımda toplam 3000 mg eder
    rates = [1000.0, 2000.0]
    assert compute_total_emission(rates, step_length=1.0) == pytest.approx(3000.0)
    # 0.5s adım süresinde yarısı
    assert compute_total_emission(rates, step_length=0.5) == pytest.approx(1500.0)

    # Geçersiz TraCI sabiti ve negatif değerler yok sayılmalı
    dirty = [1000.0, INVALID_TRACI_VALUE, -50.0, None, float("nan"), 500.0]
    assert compute_total_emission(dirty, step_length=1.0) == pytest.approx(1500.0)

    with pytest.raises(ValueError):
        compute_total_emission([1000.0], step_length=0.0)


def test_average_travel_time():
    assert compute_average_travel_time([40.0, 60.0, 80.0]) == pytest.approx(60.0)
    assert compute_average_travel_time([]) == 0.0
    assert compute_average_travel_time([-10.0, 50.0, None]) == pytest.approx(50.0)


def test_improvement_percent_cases():
    # RL daha iyi (azalma -> pozitif)
    assert calculate_improvement_percent(40.0, 30.0) == pytest.approx(25.0)
    assert format_improvement(25.0) == "+25.00%"

    # RL daha kötü (artış -> negatif)
    assert calculate_improvement_percent(40.0, 50.0) == pytest.approx(-25.0)
    assert format_improvement(-25.0) == "-25.00%"

    # Eşit -> 0.0
    assert calculate_improvement_percent(40.0, 40.0) == pytest.approx(0.0)

    # Sıfıra bölme -> None / "N/A"
    assert calculate_improvement_percent(0.0, 10.0) is None
    assert format_improvement(None) == "N/A"

    # Eksik veya geçersiz değerler -> None
    assert calculate_improvement_percent(None, 10.0) is None
    assert calculate_improvement_percent(10.0, None) is None
    assert calculate_improvement_percent(-5.0, 10.0) is None
    assert calculate_improvement_percent(10.0, -2.0) is None


def test_comparison_summary_proxy_mismatch_not_compared():
    b = {
        "scenario": "test",
        "seed": 42,
        "sim_duration": 600,
        "avg_waiting_time_s": 40.0,
        "avg_queue_length": 20.0,
        "max_queue_length": 50,
        "avg_travel_time_s": 80.0,
        "emission_value": 100000.0,
        "emission_unit": "g CO₂",
        "used_emission_proxy": False,
        "emission_proxy_name": None,
    }
    r = {
        "scenario": "test",
        "seed": 42,
        "sim_duration": 600,
        "avg_waiting_time_s": 25.0,
        "avg_queue_length": 12.0,
        "max_queue_length": 35,
        "avg_travel_time_s": 60.0,
        "emission_value": 5000.0,
        "emission_unit": "araç·s",
        "used_emission_proxy": True,
        "emission_proxy_name": "Emisyon yerine kullanılan vekil ölçüt",
    }
    summary = build_comparison_summary(b, r)
    # CO2 ile vekil ölçüt aynı metrik gibi karşılaştırılmamalı!
    assert summary["emission_comparable"] is False
    assert summary["improvements"]["emission_pct"] is None
    assert summary["improvements"]["avg_waiting_time_pct"] == pytest.approx(37.5)

def test_partial_emissions_are_reported_as_proxy():
    from evaluation.metrics import TrafficMetricsCollector

    collector = TrafficMetricsCollector(approaches={})
    collector.steps_recorded = 3
    collector.co2_available_steps = 2
    collector.co2_fallback_steps = 1
    collector.total_co2_mg = 5000
    collector.total_proxy_emission = 18
    result = collector.summarize("test")
    assert result["total_co2_g"] is None
    assert result["co2_partial_g"] == 5
    assert result["co2_coverage"] == pytest.approx(2 / 3)
    assert result["emission_value"] == 18
    assert result["emission_unit"] == "araç·s"
