"""安装推理节点、录制模块和上游许可证。"""

from setuptools import setup

setup(
    name="lerobot_infer",
    version="0.1.0",
    packages=["lerobot_infer"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/lerobot_infer"]),
        ("share/lerobot_infer", ["package.xml", "LICENSE.handumi"]),
        ("share/lerobot_infer/config", ["config/act_joints.yaml", "config/dp_tcp.yaml"]),
        ("share/lerobot_infer/launch", ["launch/lerobot_infer.launch.py"]),
    ],
    install_requires=["setuptools"],
    entry_points={"console_scripts": [
        "lerobot_infer = lerobot_infer.node:main",
        "analyze_inference = lerobot_infer.analyze_inference:main",
    ]},
)
