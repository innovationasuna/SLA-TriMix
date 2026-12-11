"""第二阶段十任务真机联合配置；复用 7def21d 的 SLA 配方，仅替换数据与统计资产。

SLA_MT_MANIFEST 指向训练脚本留档的 real10 清单；未指定时使用原始 real10 清单。
每个任务的采样概率为 frames * weight / sum(frames * weight)。清单采用
mean_frames / task_frames，因此十任务等权（清单六位小数舍入仅带来微小误差）。
峰值学习率、总步数和阶段一 20k params 路径由 stage2_run.sh 显式覆盖。
"""

import dataclasses
import json
import math
import os
from pathlib import Path

import openpi.external_config.train_robosynchallenge as _stage1


def _real_sources():
    manifest_path = Path(os.environ.get(
        "SLA_MT_MANIFEST",
        f"{_stage1._ROOT}/outputs/multitask_prep/real10/manifest.json",
    ))
    rows = json.loads(manifest_path.read_text())["sources"]
    expected_tasks = {row[0] for row in _stage1._SIM10}
    names = [row["name"] for row in rows]
    if len(names) != 10 or set(names) != expected_tasks:
        raise ValueError("real10 manifest must contain each competition task exactly once")
    sources = []
    for row in rows:
        frames, weight = int(row["frames"]), float(row["weight"])
        if frames <= 0 or not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"Invalid frame count or weight for {row['name']}")
        # 复用阶段一的 Piper joint/delta/gripper 变换，保留已定清单权重。
        sources.append(dataclasses.replace(
            _stage1._source(row["name"], row["repo_id"], frames),
            weight=weight,
        ))
    return tuple(sources)


# 模块引用不会被 external-config 扫描器当作额外 TrainConfig 注册。
real10_config = dataclasses.replace(
    _stage1.my_config,
    name="sla_robosynchallenge_real10",
    data=dataclasses.replace(
        _stage1.my_config.data,
        assets=dataclasses.replace(
            _stage1.my_config.data.assets,
            asset_id="sla_robosynchallenge_real10",
        ),
        sources=_real_sources(),
    ),
)
