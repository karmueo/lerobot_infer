# 在 Humble 中编译 ROS 包，使用独立 Python 3.12 进程执行模型和录制。
ARG RUNTIME=online
FROM ros:humble-ros-base-jammy AS base
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
WORKDIR /ws
ENV MAKEFLAGS=-j8 CMAKE_BUILD_PARALLEL_LEVEL=8

# 运动学由 ROS 节点执行，SDK 供系统 Python 3.10 使用。
FROM base AS online-sdk
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /usr/local/bin/uv
RUN uv pip install --python /usr/bin/python3 --target /usr/local/lib/python3.10/dist-packages \
    --only-binary :all: --no-deps 'Robotic_Arm==1.1.6'

FROM online-sdk AS online
COPY docker/requirements-*.txt /tmp/
COPY .deps/lerobot /tmp/lerobot
ENV UV_PYTHON_INSTALL_DIR=/opt/python
RUN --mount=type=cache,target=/root/.cache/uv \
    uv python install 3.12.14 && uv venv --python 3.12.14 /opt/infer && uv venv --python 3.12.14 /opt/record && \
    uv pip install --python /opt/infer/bin/python -r /tmp/requirements-infer.txt '/tmp/lerobot[diffusion]' && \
    uv pip install --python /opt/record/bin/python -r /tmp/requirements-record.txt

# 可选的离线构建只复用独立解释器和 wheel 内容，不复用宿主机 ROS 或虚拟环境入口。
FROM base AS offline
COPY .deps/runtime/python /opt/python
RUN /opt/python/bin/python3.12 -m venv --without-pip /opt/infer && /opt/python/bin/python3.12 -m venv --without-pip /opt/record
COPY .deps/runtime/infer /opt/infer/lib/python3.12/site-packages/
COPY .deps/runtime/record /opt/record/lib/python3.12/site-packages/
COPY .deps/rm-sdk/ /usr/local/lib/python3.10/dist-packages/

FROM ${RUNTIME} AS runtime
# 共享缓存中的个别 wheel 文件只有所有者可读，运行时使用宿主机普通用户。
RUN find /opt/infer /opt/record -type f ! -perm -004 -exec chmod a+r {} + && \
    find /opt/infer /opt/record -type d ! -perm -005 -exec chmod a+rx {} +
ENV HANDUMI_PYTHON=/opt/record/bin/python HF_HUB_OFFLINE=1
RUN /opt/infer/bin/python -c 'import cv2, torch, lerobot.export.package'
COPY src /ws/src
RUN PYTHONPATH=/ws/src/lerobot_infer /usr/bin/python3 -c 'from importlib.metadata import version; from lerobot_infer.tcp import RM75Kinematics; assert version("Robotic_Arm") == "1.1.6"; RM75Kinematics().forward([0.0] * 7)' && \
    PYTHONPATH=/ws/src/lerobot_infer /opt/record/bin/python -c 'import lerobot_infer.record_writer' && \
    source /opt/ros/humble/setup.bash && colcon build --base-paths src --merge-install --symlink-install
COPY docker/fastdds.xml /etc/fastdds.xml
ENTRYPOINT ["/bin/bash", "-ec", "source /ws/install/setup.bash && exec \"$@\"", "--"]
