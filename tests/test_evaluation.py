from pathlib import Path
from xml.etree import ElementTree as ET

from evaluation.evaluate import atomic_output, shared_route_file
from evaluation.metrics import route_sha256
from training.config import load_config
from training.train_rl import TrafficTrainingCallback, train_ppo
import pytest


def test_atomic_output_keeps_existing_file_on_failure(tmp_path):
    path = tmp_path / "result.json"
    path.write_text("previous", encoding="utf-8")
    with pytest.raises(RuntimeError):
        with atomic_output(path) as output:
            output.write("partial")
            raise RuntimeError("interrupted")
    assert path.read_text(encoding="utf-8") == "previous"
    assert list(tmp_path.iterdir()) == [path]
    with atomic_output(path) as output:
        output.write("complete")
    assert path.read_text(encoding="utf-8") == "complete"


def test_route_hash_is_independent_of_line_endings(tmp_path):
    route = tmp_path / "demand.rou.xml"
    route.write_bytes(b"<routes>\r\n</routes>\r\n")
    crlf = route_sha256(route)
    route.write_bytes(b"<routes>\n</routes>\n")
    assert route_sha256(route) == crlf


def test_custom_route_is_isolated_and_released():
    cfg = load_config()
    directions = cfg["simulation"]["approaches"]
    wider = [{"begin": 0, "end": 120, "rates_vph": dict.fromkeys(directions, 1200)}]
    empty = [{"begin": 0, "end": 120, "rates_vph": dict.fromkeys(directions, 0)}]
    with shared_route_file(cfg, "custom", 42, 120, wider) as first:
        with shared_route_file(cfg, "custom", 42, 120, empty) as second:
            assert first != second
            assert ET.parse(first).getroot().findall("vehicle")
            assert not ET.parse(second).getroot().findall("vehicle")
        assert not second.exists()
        assert first.exists()
    assert not first.exists()


def test_callback_preserves_previously_selected_policy(tmp_path, monkeypatch):
    saves = []
    monkeypatch.setattr("training.train_rl.safe_save_model", lambda model, target: saves.append(target))
    best = tmp_path / "best.zip"
    callback = TrafficTrainingCallback(
        load_config(), tmp_path / "train.csv", best, tmp_path / "latest.zip", tmp_path,
        tmp_path / "curve.png", 1000, 1000, None, initial_best_reward=-10.0,
    )
    callback.model = object()
    row = {"eval_reward": -20, "avg_waiting_time_s": 2, "avg_queue_length": 1, "total_co2_g": 100}
    callback.record_validation(row, 1000)
    assert not saves
    callback.record_validation({**row, "eval_reward": -5}, 2000)
    assert saves == [best]


def test_missing_resume_checkpoint_is_rejected(tmp_path):
    cfg = load_config()
    for key, value in cfg["paths"].items():
        if value.startswith("outputs/"):
            cfg["paths"][key] = str(tmp_path / Path(value).relative_to("outputs"))
    with pytest.raises(FileNotFoundError, match="resume"):
        train_ppo(config=cfg, total_timesteps=10, n_envs=1, resume=True)
