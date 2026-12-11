# RoboSyn pi0.5 真机推理：要运行的命令

在 5060Ti（主机名 `lab-pc`）本机的终端里按顺序执行。每一步开一个新终端，**都不要进 conda**（终端提示符前如果有 `(base)` 之类，先 `conda deactivate`）。
详细说明见 `/data/robosyn/deploy/README.md`。

**标记**：**⚠️ 机械臂会动** = 执行后机械臂会真的运动，执行前确认周围没人、桌面摆好；**✅ 不动** = 只打印动作（dry run），机械臂不动。
每条命令都写成完整的一行，不用自己再加参数。

## 常用：机械臂回零位 / 移到起始姿态

**⚠️ 机械臂会动**（速度 10%）
```bash
bash /data/robosyn/deploy/home.sh zero                          # 两臂回零位，夹爪张开
bash /data/robosyn/deploy/home.sh start table_rearrangement     # 两臂移到该任务的官方起始姿态
```
两条都是同时发给左右臂、速度 10%。部署节点在运行时脚本会拒绝执行（先 Ctrl+C 停掉部署节点）。

---

## 第 1 步：激活 CAN、启动双臂（与手册相同，只多一行 `export`）

```bash
cd ~/piper_ros
bash find_all_can_port.sh
# 这台机器（11-06 核对）：左臂适配器在 USB 1-1.3，右臂在 1-1.1.2；换了 USB 口要用 find_all_can_port.sh 重新确认
bash can_activate.sh can_left 1000000 "1-1.3:1.0"
bash can_activate.sh can_right 1000000 "1-1.1.2:1.0"
bash find_all_can_port.sh
source install/setup.bash
export PYTHONPATH=/data/robosyn/pylib:$PYTHONPATH    # 用我们目录里的 piper_sdk 0.6.2
ros2 launch piper start_two_piper.launch.py can_left_port:=can_left can_right_port:=can_right auto_enable:=true girpper_exist:=true
```
- `export` 那一行只影响这个终端启动的双臂节点：用 `/data/robosyn/pylib` 里的 piper_sdk 0.6.2（Linux 下 CAN 收发分开，减少延迟和发送失败）。不加这行就是机器上原来的 0.6.1（`~/.local`），两者接口相同。
- 确认正在运行的节点用的是哪个版本：
  ```bash
  for p in $(pgrep -f piper_single_ctrl); do tr '\0' '\n' < /proc/$p/environ | grep -q /data/robosyn/pylib && echo "$p: 0.6.2" || echo "$p: 0.6.1"; done
  ```

## 第 2 步：启动 3 个相机（640x480，与官方数据一致）

已经按手册（640x360）开着的话，先在那些终端里 `Ctrl+C` 关掉。三条命令各开一个终端：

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
```
```bash
ros2 launch realsense2_camera rs_launch.py \
    camera_namespace:='dualpiper' \
    camera_name:='middle_camera' \
    align_depth.enable:=true \
    initial_reset:=true \
    diagnostics_period:=2.0 \
    serial_no:="'334622072887'" \
    rgb_camera.color_profile:=640x480x30 \
    depth_module.depth_profile:=640x480x30
```
```bash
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

检查分辨率（应都是 `height: 480 width: 640`）：
```bash
source /opt/ros/humble/setup.bash
for c in left middle right; do echo $c; ros2 topic echo --once /dualpiper/${c}_camera/color/camera_info | grep -E "^(height|width)"; done
```

## 第 3 步：启动推理服务（加载 checkpoint）

```bash
source /data/robosyn/RoboSynChallenge/scripts/activate.sh pi05
cd /data/robosyn/deploy
python serve_pi05.py --task click_bell
```
- 任务名：`click_bell` `drawer_open_place` `handle_basket` `items_handover` `manipulate_pipette` `table_rearrangement` `water_pouring`（`mixer_operating` 等还没有 checkpoint）。
- 默认加载该任务的 29999 步。换步数：
  ```bash
  python serve_pi05.py --task click_bell --ckpt /data/robosyn/checkpoints/pi05/click_bell/clean47_b64_s30k/25000
  ```
  已下完的步数：`ls /data/robosyn/checkpoints/pi05/*/*/*/.download_ok`
- 推理服务默认不再按训练数据范围截断关节（11-09 起，`--joint-margin` 默认 -1）；关节只受部署节点里的仿真限位（URDF，已放宽到覆盖全部官方真机数据）限制。需要按训练范围截断时加 `--joint-margin 0.1`（训练数据 1%–99% 分位外 0.1 rad）。
  开始前机械臂如果不在这个范围里，第一组动作会把它拉进来，所以**先执行 `home.sh start <任务名>`**。
- 等出现 `warm-up done ... serving on :2100` 再做下一步（约 1–1.5 分钟；这行可能被 JAX 的日志淹没）。
  也可以在另一个终端检查，返回 checkpoint 和 prompt 就说明服务已就绪：
  ```bash
  curl -s http://127.0.0.1:2100/health
  ```

## 第 3.5 步：摆放与起始姿态（table_rearrangement）

1. **相机视角**：官方顶部相机是从高处几乎垂直向下拍桌面（画面里全是桌面，下方两角露出机器人前端），见
   `/data/robosyn/deploy/ref_camera_compare.jpg`（上排官方，下排我们 11-06 的画面）。我们的 middle 相机现在偏低、斜着拍到墙，
   与训练画面差别很大，需要调高、调成俯视后再测。
2. **物品摆放**：盘子在中间偏远处，勺子在左、叉子在右，竖放、头朝远处，见 `/data/robosyn/deploy/ref_table_rearrangement_start.jpg`。
3. **起始姿态**：官方 52 条回合开始时的平均姿态（关节 3 约 -0.35、关节 5 约 +0.42 rad，夹爪半开 0.04 m）。
   机械臂移过去（速度 10%）——**⚠️ 机械臂会动**：
```bash
bash /data/robosyn/deploy/home.sh start table_rearrangement
```

## 第 4 步：启动部署节点

先在新终端里进入目录：
```bash
source /opt/ros/humble/setup.bash
cd /data/robosyn/deploy
```

**4a. 空跑 —— ✅ 不动**（只打印动作）。先确认打印的第一步接近当前关节、方向合理，然后 `Ctrl+C` 停掉。
```bash
python3 deploy_node_pi05.py --config deploy_pi05.json
```

**4b. 真跑 —— ⚠️ 机械臂会动**（速度 50%，100 秒后自动停，随时 `Ctrl+C`）
```bash
python3 deploy_node_pi05.py --config deploy_pi05.json --set dry_run=false
```
- 其他参数也可以这样临时改，例如 `--set arm_speed_percent=30 --set gripper_effort=1.0`。
- 机械臂速度 `"arm_speed_percent": 50`；每次推理执行 10 步、10 Hz；100 秒后自动停（`"max_runtime_s"`）。
- 随时 `Ctrl+C` 停止。

## 第 5 步：结束

1. 部署节点终端 `Ctrl+C`，推理服务终端 `Ctrl+C`。
2. 回零位（关节归零，夹爪张开 0.1 m）——**⚠️ 机械臂会动**：
```bash
bash /data/robosyn/deploy/home.sh zero
```
3. 别人要用相机时，按手册原命令（640x360）重启相机。

---

## 实验台网页（手机可用）

手机或电脑浏览器打开 **http://<robot-pc-ip>:8780**（同一内网）。可以选任务和 checkpoint、标物体位置、开始/停止推理、回零、回放录像、记录结果。
网页负责启停推理服务和部署节点（不用再手动跑第 3、4 步）；双臂（第 1 步）和相机（第 2 步）仍在终端里启动。
没在运行时启动：
```bash
bash /data/robosyn/lab/run.sh        # 日志在终端；或后台：setsid -f bash -c "/data/robosyn/lab/run.sh > /data/robosyn/lab/logs/app.log 2>&1"
```
停止：`pkill -f "robosyn/lab/app.py"` 或在运行它的终端 Ctrl+C。实验记录在 `/data/robosyn/lab/experiments/<时间>_<任务>/`。

**相机视角对齐**（11-10 加）：网页"标定"页最上面的"相机视角对齐"卡片，点标题展开（折叠时不拉画面、不轮询）。用来把中间相机调成官方顶部相机的视角：实时画面上可叠官方参考画面（半透明/轮廓线/闪烁/差异），并按官方相机模型画出两臂当前关节角下手臂应在的位置（线 + 夹爪圈）。
- 中间相机必须是 **640×480**（按手册 640×360 启动时卡片会提示"不是 4:3"，叠加和标记都不准）。
- "移到参考姿态"/"原路返回并回零"**⚠️ 机械臂会动**（速度 10%，沿官方示范路径分段走，约 12 个路点）。第一次用时一只手放在网页顶部红色"停止"上；停止后已经发出的那一个路点会走完再停住。
- 桌面先清空。参考姿态与路径在 `data/align_refs.json`，生成脚本和说明在本机 `work/cam_align/`（`make_refs.py`、`README.md`）。

**物体检测模型**（11-10 加）：网页识别栏先用检测模型认官方 10 个任务的物体（YOLO11n，只用官方真机数据训练，CPU/onnxruntime，每帧约 15 ms），框上标"模型"；拍空桌背景后在物体库里教的物体标"库"，用来认模型不认识的东西。文件：`/data/robosyn/lab/models/objdet.onnx`、`/data/robosyn/lab/models/objdet.json`，推理代码 `/data/robosyn/lab/objdet.py`；训练和评估见本机 `work/objdet/README.md`。
- 想停用：把 `models/objdet.onnx` 改名（如 `objdet.onnx.off`）后重启网页，识别就回到原来的"背景对比 + 物体库"。网页启动日志里有一行 `[objdet] loaded …`（或 `[objdet] not loaded …`）。

## 附：相机网页（只读）

实时看 3 个相机和双臂关节，不发任何指令。浏览器打开 `http://<robot-pc-ip>:8765`（在这台机器上用 `http://127.0.0.1:8765`）。
没在运行时启动：
```bash
source /opt/ros/humble/setup.bash
cd /data/robosyn/deploy
python3 camera_webui.py --port 8765      # 默认 5 fps；网络慢时加 --fps 2
```
停止：`pkill -f camera_webui.py`

## 附：夹爪测量（换夹爪或重新标定后用）

夹爪全开（关节会移到 0 位）——**⚠️ 机械臂会动**：
```bash
ros2 topic pub --once /joint_ctrl_cmd_left sensor_msgs/msg/JointState "{name: ['joint1','joint2','joint3','joint4','joint5','joint6','joint7'], position: [0.0,0.0,0.0,0.0,0.0,0.0,0.1], velocity: [0,0,0,0,0,0,10], effort: [0,0,0,0,0,0,0.5]}"
ros2 topic pub --once /joint_ctrl_cmd_right sensor_msgs/msg/JointState "{name: ['joint1','joint2','joint3','joint4','joint5','joint6','joint7'], position: [0.0,0.0,0.0,0.0,0.0,0.0,0.1], velocity: [0,0,0,0,0,0,10], effort: [0,0,0,0,0,0,0.5]}"
```
夹爪合拢（关节会移到 0 位）——**⚠️ 机械臂会动**：
```bash
ros2 topic pub --once /joint_ctrl_cmd_left sensor_msgs/msg/JointState "{name: ['joint1','joint2','joint3','joint4','joint5','joint6','joint7'], position: [0.0,0.0,0.0,0.0,0.0,0.0,0.0], velocity: [0,0,0,0,0,0,10], effort: [0,0,0,0,0,0,0.5]}"
ros2 topic pub --once /joint_ctrl_cmd_right sensor_msgs/msg/JointState "{name: ['joint1','joint2','joint3','joint4','joint5','joint6','joint7'], position: [0.0,0.0,0.0,0.0,0.0,0.0,0.0], velocity: [0,0,0,0,0,0,10], effort: [0,0,0,0,0,0,0.5]}"
```
查看读数（只读，第 7 个值是夹爪开度，米）：
```bash
ros2 topic echo --once /joint_states_left
ros2 topic echo --once /joint_states_right
```
11-06 实测：全开两边都是 0.0995 m，合拢 0.0011–0.0013 m，推理服务的换算系数用 0.1。

## 附：排查

确认终端连的是这台机器、节点在运行：
```bash
hostname; hostname -I; pgrep -af "piper|realsense" | cut -c1-120
```
应输出本机用户名、`<robot-pc-ip>`，以及两个 `piper_single_ctrl`、三个 `realsense2_camera_node`。

网络被占满、远程连不上时，停掉我们的 checkpoint 下载（可续传）：
```bash
pkill -f "fetch.py filelist"
```
