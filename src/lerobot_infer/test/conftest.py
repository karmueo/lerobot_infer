from pathlib import Path

import pytest
import yaml


@pytest.fixture
def control_yaml(tmp_path):
    """用模拟路径和固定控制参数测试，不依赖现场填写的模型及调速设置。"""
    template = Path(__file__).parents[1] / "config/t4_control.yaml"
    params = yaml.safe_load(template.read_text())
    params.update(backend="torch", checkpoint_path="fake-model", export_path="",
                  velocity_scale=0.25, record_enabled=False)
    path = tmp_path / template.name
    path.write_text(yaml.safe_dump(params))
    return path
