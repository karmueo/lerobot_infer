"""为测试提供隔离的分层 ACT 推理配置。"""

from pathlib import Path

import pytest
import yaml


@pytest.fixture
def control_yaml(tmp_path):
    """用模拟路径和固定控制参数测试，不依赖现场填写的模型及调速设置。"""
    template = Path(__file__).parents[2] / "lerobot_infer/config/act_joints.yaml"
    params = yaml.safe_load(template.read_text())
    params["model"]["backend"] = "torch"
    params["model"]["torch"]["checkpoint_path"] = "fake-model"
    params["model"]["tensorrt"]["export_path"] = ""
    params["diagnostics"]["recording"]["enabled"] = False
    path = tmp_path / template.name
    path.write_text(yaml.safe_dump(params))
    return path
