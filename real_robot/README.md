# 真机代码

| 目录 | 内容 | 上游 |
|---|---|---|
| `robo_orchard_deploy_ros2/` | Horizon 的 ROS 2 部署包，**原样导入**（`5f5e7e7`，Apache-2.0） | https://github.com/HorizonRobotics/robo_orchard_deploy_ros2 |
| `deploy/` | 我们的推理服务、部署节点、回零脚本、相机查看、部署说明和命令表 | 节点基于上面包里的 `dual_arm_sync_deploy_node.py` 和机器上已有的 pi0.5 适配节点改写，推理服务沿用其中 `example/robo_orchard_deploy/model_infer_server.py` 的 `/openpi` 接口 |
| `lab/` | 实验台网页（启停推理、相机、记录、标定、物体识别） | 自写 |

策略部分（RTC、异步分块、预热）在 `RoboSynChallenge/policy/pi05/`，那里的 OpenPi 来自官方 RoboSynChallenge，对比基准是 `official` 分支。
机械臂和相机驱动用机器上现有的 `agilexrobotics/piper_ros` 和 `realsense2_camera`，没有改动。
