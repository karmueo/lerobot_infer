from setuptools import setup

setup(
    name="infer_karboard",
    version="0.1.0",
    packages=["infer_karboard"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/infer_karboard"]),
        ("share/infer_karboard", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["infer_karboard = infer_karboard.node:main"]},
)
