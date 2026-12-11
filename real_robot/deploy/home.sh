#!/bin/bash
# 双臂移到固定姿态（速度 10%）。用法：
#   bash /data/robosyn/deploy/home.sh zero            # 两臂回零位，夹爪张开（与手册"回到原点"相同）
#   bash /data/robosyn/deploy/home.sh start <任务名>   # 两臂移到该任务官方示范的平均起始姿态
# 执行前确认机械臂周围没有障碍物；部署节点要先停掉，否则会和它的指令冲突。
set -e
source /opt/ros/humble/setup.bash
pub() {  # pub <left|right> "<j1..j6,夹爪米>"
  ros2 topic pub --once /joint_ctrl_cmd_$1 sensor_msgs/msg/JointState \
    "{name: ['joint1','joint2','joint3','joint4','joint5','joint6','joint7'], position: [$2], velocity: [0,0,0,0,0,0,10], effort: [0,0,0,0,0,0,1.0]}" >/dev/null
}
if pgrep -f "[d]eploy_node_pi05" >/dev/null; then echo "部署节点还在运行，先 Ctrl+C 停掉它"; exit 1; fi
case "$1" in
  zero) L="0,0,0,0,0,0,0.1"; R="0,0,0,0,0,0,0.1" ;;
  start)
    case "$2" in
  click_bell) L="-0.055,-0.032,0.025,0.191,0.382,-0.109,0.0000"; R="0.029,0.008,-0.234,0.103,0.327,-0.095,0.0150" ;;
  drawer_open_place) L="0.037,0.004,-0.267,-0.195,0.316,0.263,0.0501"; R="0.004,0.016,-0.292,-0.010,0.398,0.006,0.0422" ;;
  handle_basket) L="0.070,0.004,-0.338,-0.128,0.324,0.166,0.0879"; R="-0.018,0.010,-0.297,-0.053,0.318,0.100,0.0883" ;;
  items_handover) L="0.030,0.013,-0.215,-0.306,0.251,0.358,0.0272"; R="-0.016,0.020,-0.248,-0.006,0.297,0.037,0.0309" ;;
  manipulate_pipette) L="0.023,0.004,-0.273,-0.152,0.305,0.179,0.0231"; R="0.011,0.014,-0.312,0.003,0.395,0.001,0.0631" ;;
  table_rearrangement) L="0.035,0.004,-0.378,-0.090,0.445,0.138,0.0391"; R="0.005,0.011,-0.333,-0.081,0.402,0.105,0.0400" ;;
  water_pouring) L="0.048,0.007,-0.380,-0.061,0.390,0.106,0.0881"; R="0.005,0.008,-0.359,-0.046,0.404,0.098,0.0925" ;;
      *) echo "用法: bash home.sh start <任务名>，任务名: click_bell drawer_open_place handle_basket items_handover manipulate_pipette table_rearrangement water_pouring"; exit 1 ;;
    esac ;;
  *) echo "用法: bash home.sh zero | bash home.sh start <任务名>"; exit 1 ;;
esac
echo "左臂 -> [$L]"; pub left "$L"
echo "右臂 -> [$R]"; pub right "$R"
echo "已发送（速度 10%，移动需要几秒）"
