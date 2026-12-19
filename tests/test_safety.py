"""
Trafik Işığı Güvenlik Katmanı Testleri (tests/test_safety.py).

Çakışan faz engelleme, minimum yeşil süresi, sarı geçiş süresi,
tüm kırmızı boşaltma aşaması, geçersiz eylem kontrolü ve izin verilen
faz geçiş sırasını doğrular.
"""

from __future__ import annotations

import pytest

from env.traffic_env import TrafficSafetyController, is_phase_state_safe
from training.config import load_config, resolve_path


def test_conflicting_phases_are_rejected():
    cfg = load_config()
    net_file = resolve_path(cfg["paths"]["net_file"])

    # Çakışan dik akımlara aynı anda yeşil -> GÜVENLİ DEĞİL
    ok, msg = is_phase_state_safe("GGGgGGGgGGGgGGGg", net_file=net_file)
    assert ok is False
    assert "GÜVENLİK İHLALİ" in msg

    # Karşıdan gelen düz akımla çakışan sola dönüşe öncelikli 'G' vermek -> net.xml foes matrisi yakalamalı
    ok_left_conflict, msg_left = is_phase_state_safe("GGGgrrrrGGGGrrrr", net_file=net_file)
    assert ok_left_conflict is False
    assert "GÜVENLİK İHLALİ" in msg_left

    # Geçiş öncelikli düz akımlar ('G') + yol veren sola dönüş ('g') -> GÜVENLİ
    ok2, _ = is_phase_state_safe("GGGgrrrrGGGgrrrr", net_file=net_file)
    assert ok2 is True

    ok3, _ = is_phase_state_safe("GGGgGrrrGGGgrrrr", net_file=net_file)
    assert ok3 is False

    # Geçersiz uzunluk ve geçersiz karakterler
    assert is_phase_state_safe("GGGg", net_file=net_file)[0] is False
    assert is_phase_state_safe("XXXXrrrrXXXXrrrr", net_file=net_file)[0] is False


def test_configured_phases_pass_net_xml_conflict_check():
    cfg = load_config()
    net_file = resolve_path(cfg["paths"]["net_file"])
    for name, state in cfg["traffic_light"]["phases"].items():
        ok, msg = is_phase_state_safe(state, net_file=net_file)
        assert ok is True, f"Faz '{name}' güvenlik testinden geçemedi: {msg}"


def test_min_green_and_yellow_transition_enforced():
    cfg = load_config()
    net_file = resolve_path(cfg["paths"]["net_file"])
    ctrl = TrafficSafetyController(cfg["traffic_light"], net_file=net_file)
    ctrl.reset()

    assert ctrl.current_phase == 0
    assert ctrl.min_green == 10
    assert ctrl.yellow_time == 3
    assert ctrl.all_red_time == 1

    # green_elapsed = 0 < 10 -> geçiş reddedilmeli
    plan_early = ctrl.plan_action(1, sim_time=0.0)
    assert plan_early.switched is False
    assert plan_early.safety_override is True
    assert ctrl.current_phase == 0

    # 5 saniye sonra (5 < 10) -> hâlâ reddedilmeli
    ctrl.advance_green_time(5)
    plan_still_early = ctrl.plan_action(1, sim_time=5.0)
    assert plan_still_early.switched is False
    assert plan_still_early.safety_override is True
    assert ctrl.current_phase == 0

    # 10 saniye tamamlandı -> geçiş onaylanmalı ve 3s sarı + 1s tüm kırmızı içermeli
    ctrl.advance_green_time(5)
    plan_ok = ctrl.plan_action(1, sim_time=10.0)
    assert plan_ok.switched is True
    assert plan_ok.safety_override is False
    assert plan_ok.yellow_steps == 3
    assert plan_ok.yellow_state == cfg["traffic_light"]["phases"]["ns_yellow"]
    assert plan_ok.all_red_steps == 1
    assert plan_ok.all_red_state == cfg["traffic_light"]["phases"]["all_red"]
    assert plan_ok.target_green_phase == 1
    assert plan_ok.target_green_state == cfg["traffic_light"]["phases"]["ew_green"]
    assert ctrl.current_phase == 1

    # Yeni fazda tekrar 10s tamamlanmadan 0'a geri dönülmemeli
    ctrl.advance_green_time(5)
    plan_back_early = ctrl.plan_action(1, sim_time=19.0)
    assert plan_back_early.switched is False
    assert plan_back_early.safety_override is True
    assert ctrl.current_phase == 1

    # 10s tamamlanınca tekrar Faz 0'a geçebilmeli
    ctrl.advance_green_time(5)
    plan_back_ok = ctrl.plan_action(1, sim_time=24.0)
    assert plan_back_ok.switched is True
    assert plan_back_ok.target_green_phase == 0
    assert plan_back_ok.yellow_state == cfg["traffic_light"]["phases"]["ew_yellow"]


def test_invalid_actions_raise_error():
    cfg = load_config()
    ctrl = TrafficSafetyController(cfg["traffic_light"])
    ctrl.reset()

    for bad_action in [-1, 2, 99, "switch", None, [0, 1]]:
        with pytest.raises(ValueError):
            ctrl.plan_action(bad_action, sim_time=15.0)


def test_max_green_fairness_override():
    cfg = load_config()
    ctrl = TrafficSafetyController(cfg["traffic_light"])
    ctrl.reset()

    ctrl.advance_green_time(ctrl.max_green)
    # Ajan 0 (koru) dese bile max_green aşıldığı için güvenli geçiş yapılmalı
    plan = ctrl.plan_action(0, sim_time=float(ctrl.max_green))
    assert plan.switched is True
    assert plan.safety_override is True
    assert plan.yellow_steps == ctrl.yellow_time
    assert plan.target_green_phase == 1

@pytest.mark.parametrize("phase,replacement", [
    ("all_red", "rrrrGGGgrrrrGGGg"),
    ("ns_yellow", "rrrryyyyrrrryyyy"),
    ("ns_green", "rrrrGGGgrrrrGGGg"),
])
def test_phase_role_is_checked(phase, replacement):
    cfg = load_config()
    cfg["traffic_light"]["phases"][phase] = replacement
    with pytest.raises(ValueError):
        TrafficSafetyController(cfg["traffic_light"], resolve_path(cfg["paths"]["net_file"]))


def test_missing_conflict_matrix_is_rejected(tmp_path):
    cfg = load_config()
    network = tmp_path / "no-matrix.xml"
    network.write_text("<net><junction id='other'/></net>", encoding="utf8")
    with pytest.raises(ValueError, match="çakışma matrisi"):
        TrafficSafetyController(cfg["traffic_light"], network)
