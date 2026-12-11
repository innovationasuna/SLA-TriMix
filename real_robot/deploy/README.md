# RoboSyn pi0.5 真机推理（5060Ti 双臂 piper）

本目录 `/data/robosyn/deploy/` 只放我们自己的推理服务和部署节点。机械臂、相机沿用机器上现有的 `~/piper_ros` 和 realsense，不改动它们。

| 文件 | 作用 |
|---|---|
| `serve_pi05.py` | 推理服务，加载我们的 pi0.5 checkpoint，HTTP 接口 `POST /openpi`（与 lab-pc 的服务相同） |
| `deploy_node_pi05.py` | ROS2 部署节点：订阅双臂关节和 3 路相机，请求推理服务，下发关节指令 |
| `deploy_pi05.json` | 部署节点配置（话题、频率、每次执行步数、安全参数） |
| `offline_check.py` | 离线检查：用真机数据的帧走一遍推理服务，不需要 ROS、不碰机械臂 |

checkpoint 在 `/data/robosyn/checkpoints/pi05/<任务>/<实验>/<步数>/`，有 `.download_ok` 的才是完整的。

## 和"松灵双臂操作手册"真机推理一章的对应

| 手册步骤 | 我们怎么做 |
|---|---|
| 激活 CAN、启动双臂控制节点 | **完全照手册**（`cd ~/piper_ros` …） |
| 启动 3 个相机节点 | 照手册，但 **分辨率改成 640x480**（训练数据是 640x480，手册里的 640x360 长宽比不同） |
| 启动推理节点（`conda activate RoboTwin; python model_infer_server.py`） | 换成下面第 3 步 |
| 启动数据打包节点（`ros2 launch robo_orchard_deploy …`） | 换成下面第 4 步 |

## 1. 激活 CAN、启动双臂（照手册）

```bash
cd ~/piper_ros
bash find_all_can_port.sh
bash can_activate.sh can_left 1000000 "1-10.2.2:1.0"   # USB 口以插拔验证为准
bash can_activate.sh can_right 1000000 "1-10.1:1.0"
bash find_all_can_port.sh
source install/setup.bash
ros2 launch piper start_two_piper.launch.py can_left_port:=can_left can_right_port:=can_right auto_enable:=true girpper_exist:=true
```

## 2. 启动 3 个相机（与手册相同，只把两处分辨率 640x360 改成 640x480）

```bash
ros2 launch realsense2_camera rs_launch.py \
    camera_namespace:='dualpiper' \
    camera_name:='left_camera' \
    align_depth.enable:=true \
    initial_reset:=true \
    diagnostics_period:=2.0 \
    serial_no:="'336222071773'" \
    rgb_camera.color_profile:=640x480x30 \
    depth_module.depth_profile:=640x480x30

ros2 launch realsense2_camera rs_launch.py \
    camera_namespace:='dualpiper' \
    camera_name:='middle_camera' \
    align_depth.enable:=true \
    initial_reset:=true \
    diagnostics_period:=2.0 \
    serial_no:="'334622072887'" \
    rgb_camera.color_profile:=640x480x30 \
    depth_module.depth_profile:=640x480x30

ros2 launch realsense2_camera rs_launch.py \
    camera_namespace:='dualpiper' \
    camera_name:='right_camera' \
    align_depth.enable:=true \
    initial_reset:=true \
    diagnostics_period:=2.0 \
    serial_no:="'317622073745'" \
    rgb_camera.color_profile:=640x480x30 \
    depth_module.depth_profile:=640x480x30
```
三个相机都是 Intel RealSense D435（11-06 查询），官方采数据用的也是 D435、640x480，所以要用 640x480 才能和训练画面一致（D435 彩色传感器是 16:9，640x360 是全宽画面，视野和长宽比都与训练数据不同）。用完后按手册原命令（640x360）重启相机，以免影响别人。只是启动参数，不改任何配置文件；下次按手册原命令启动就恢复 640x360。

相机对应：middle → 模型的顶部相机 `cam_high`；left / right → 左 / 右腕部相机。

## 3. 启动推理服务（新终端，不要进 conda）

```bash
source /data/robosyn/RoboSynChallenge/scripts/activate.sh pi05
cd /data/robosyn/deploy
python serve_pi05.py --task click_bell
# 指定 checkpoint：--ckpt /data/robosyn/checkpoints/pi05/click_bell/clean47_b64_s30k/25000
```
等到日志出现 `warm-up done … serving on :2100` 再进行下一步（加载加预热约 1–2 分钟）。
默认使用该任务训练时的英文 prompt；任务名见 `python serve_pi05.py -h`。

## 4. 启动部署节点（新终端，不要进 conda）

```bash
source /opt/ros/humble/setup.bash
cd /data/robosyn/deploy
python3 deploy_node_pi05.py --config deploy_pi05.json
```
- `deploy_pi05.json` 默认 `"dry_run": true`：只打印模型给出的动作，**不下发**。先这样跑，确认动作合理、方向正确，再改成 `false`。
- `"max_runtime_s"` 到时自动停止（默认 300 s）；任一路关节或相机超过 `"stale_s"`（2 s）没有新数据也会停止（启动后 `"startup_grace_s"` 5 s 内不查），原因写在日志 `STOP_REASON` 行和 deploy_*.jsonl；`Ctrl+C` 随时停止。
- `"smooth"`（默认 false）：对 12 个臂关节的指令做一欧元滤波（夹爪不动），慢时平滑、快时几乎不滞后；`smooth_min_cutoff`（默认 2 Hz，越小越稳）、`smooth_beta`（默认 10，越大越跟手）。默认参数在真机日志上离线估计：抖动（二阶差分）减少约 40%，滞后约 0.4 步；没在真机上验证。
- `"rtc_blend_steps"`（默认 0 = 关，`deploy_pi05.json` 里设 3）：只在 RTC 下生效。新一段的前 K 步与上一段在同一时刻的计划加权混合（新段权重 1/(K+1)、2/(K+1)…），只混 12 个臂关节，夹爪用新一段，在滤波之前。11-10 真机 click_bell：交界处指令的二阶差分从 0.007–0.014 降到与段内相同（约 0.002），每次混合的关节改动中位 0.01 rad、最大 0.03 rad。

停止后回原点：手册"机械臂回到原点"一节的两条 `ros2 topic pub` 命令。

## 单位约定（重要）

- 关节：弧度，顺序左 joint1–6、左夹爪、右 joint1–6、右夹爪，与官方真机数据一致。
- 夹爪：训练数据是 0–1 开合比例（1 = 全开），piper_ros 用米。推理服务在进出时换算，系数为全开时的米数，左右都是
  `0.1`（11-06 实测：两个夹爪全开读数都是 0.0995 m，合拢 0.0011–0.0013 m；换算后全开 0.995，与官方数据最大值 0.996 一致）。
  更换夹爪或重新标定后要重测（命令见 `/data/robosyn/COMMANDS.md`），不一致就用 `--gripper-scale-left/--gripper-scale-right` 改。
- 执行：模型一次输出 50 步，每次只执行前 10 步（`exec_steps`，与官方评测相同），按 10 Hz 下发，然后用最新画面再推理。

## 离线检查（不需要机械臂）

```bash
source /data/robosyn/RoboSynChallenge/scripts/activate.sh pi05
cd /data/robosyn/deploy
python serve_pi05.py --task click_bell &          # 等 serving 出现
python offline_check.py sample_click_bell_ep5.npz
```
样本取自官方真机数据（训练集里的回合），只用来确认数据链路没接错。
