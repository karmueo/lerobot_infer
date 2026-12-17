from setuptools import setup

setup(
    name="lerobot_control",
    version="0.1.0",
    packages=["lerobot_control"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/lerobot_control"]),
        ("share/lerobot_control", ["package.xml"]),
        ("share/lerobot_control/config", ["config/act_joints.yaml", "config/dp_tcp.yaml"]),
        ("share/lerobot_control/launch", ["launch/lerobot_control.launch.py"]),
    ],
    install_requires=["setuptools"],
    entry_points={"console_scripts": [
        "lerobot_control = lerobot_control.node:main",
    ]},
)
