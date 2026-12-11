#!/bin/bash
# 启动 RoboSyn 实验台网页（端口 8780）。手机浏览器打开 http://<robot-pc-ip>:8780
cd "$(dirname "$0")"
source /opt/ros/humble/setup.bash
source ~/piper_ros/install/setup.bash
exec /usr/bin/python3 app.py --port 8780
