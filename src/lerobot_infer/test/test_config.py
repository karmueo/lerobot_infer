from pathlib import Path

import pytest
import yaml

from lerobot_infer.config import PARAMETERS, load_config
from lerobot_infer.trajectory import ActionSchedule

ROOT = Path(__file__).resolve().parents[1] / "config"


def test_control_boundary(tmp_path):
    params = load_config(ROOT / "t4_control.yaml")
    assert params.keys() == PARAMETERS.keys()
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(dict(params, control_enabled=True)))
    with pytest.raises(ValueError, match="control_enabled"):
        load_config(path, prediction_only=True)
    path.write_text(yaml.safe_dump(dict(params, control_enabled=False)))
    assert not load_config(path, prediction_only=True)["control_enabled"]


@pytest.mark.parametrize("change", [
    "control_enabled: true", "experiment: T4", "control_enabled: 'false'",
    "control_enabled: yes", "replan_steps: true", "replan_steps: 51",
    "max_execution_steps: 51", "velocity_scale: .nan", "device: bad",
])
def test_invalid_config(tmp_path, change):
    path = tmp_path / "bad.yaml"
    data = (ROOT / "t4_control.yaml").read_text()
    key = change.split(":")[0]
    if change != "control_enabled: true":
        data = "\n".join(line for line in data.splitlines() if not line.startswith(key + ":"))
    path.write_text(data + "\n" + change)
    with pytest.raises(ValueError, match="bad.yaml"):
        load_config(path)


@pytest.mark.parametrize("data", [None, "", "[]", "{}", "a: [", "backend: torch\n"])
def test_missing_or_malformed_config(tmp_path, data):
    path = tmp_path / "missing.yaml"
    if data is not None:
        path.write_text(data)
    with pytest.raises(ValueError, match="missing.yaml"):
        load_config(path)


def test_changes_take_effect_without_rebuild(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    path = Path("custom.yaml")
    params = load_config(ROOT / "t4_control.yaml")
    params["replan_steps"] = 10  # Keep both test horizons valid regardless of the live profile.
    for horizon in (21, 30):
        params["max_execution_steps"] = horizon
        path.write_text(yaml.safe_dump(params))
        schedule = ActionSchedule(load_config(path))
        schedule.accept(1, 0, [[0.0] * 8] * 50, 0, 0.1)
        assert schedule.layers[0][0].end == pytest.approx(horizon / 30)
        assert load_config("~/custom.yaml") == params
