#!/usr/bin/env python3
"""重新标定夹爪零点（按官方 piper_set_gripper_zero.py 的做法）。

11-09 发现左夹爪零点偏了约 45 mm：读数 0 时两指还张着一半，全开只读 0.0554 m（11-06 两边全开都是 0.0995 m）。
步骤：夹爪失能（手指可以用手推动）→ 倒计时期间用手把两指捏到完全合拢并保持 → 把当前位置设为零点 → 重新使能。
用法（在 5060Ti 上，双臂节点可以继续运行）：
    python3 gripper_zero.py --can can_left --wait 10
之后用 COMMANDS.md "附：夹爪测量" 里的命令全开 / 合拢，读数应分别约 0.0995 和 0.001 m。
"""
import argparse
import sys
import time

sys.path.insert(0, "/data/robosyn/pylib")
from piper_sdk import C_PiperInterface_V2  # noqa: E402


def read_mm(p):
    return p.GetArmGripperMsgs().gripper_state.grippers_angle / 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--can", default="can_left")
    ap.add_argument("--wait", type=int, default=10, help="失能后留给手动合拢的秒数")
    a = ap.parse_args()
    p = C_PiperInterface_V2(a.can)
    p.ConnectPort()
    time.sleep(0.5)
    print(f"[{a.can}] 标定前读数 {read_mm(p):.1f} mm", flush=True)
    p.GripperCtrl(0, 1000, 0x00, 0)          # 失能：手指可以用手推动
    print("夹爪已失能。现在用手把两指捏到完全合拢，保持住，直到提示设零点完成。", flush=True)
    for i in range(a.wait, 0, -1):
        print(f"  {i} s  当前读数 {read_mm(p):.1f} mm", flush=True)
        time.sleep(1)
    p.GripperCtrl(0, 1000, 0x00, 0xAE)       # 当前位置设为零点
    time.sleep(0.5)
    print(f"已设零点，读数 {read_mm(p):.1f} mm（应接近 0）。可以松手。", flush=True)
    p.GripperCtrl(0, 1000, 0x01, 0)          # 重新使能，目标 0（保持合拢）
    time.sleep(1.0)
    print(f"已重新使能，读数 {read_mm(p):.1f} mm", flush=True)


if __name__ == "__main__":
    main()
