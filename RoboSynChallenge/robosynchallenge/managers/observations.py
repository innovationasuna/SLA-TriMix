# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

from __future__ import annotations

import torch
import os

from tensordict import TensorDict
from typing import TYPE_CHECKING, Literal, Union, List, Dict, Sequence

from embodichain.lab.sim.objects import RigidObject, Articulation, Robot
from embodichain.lab.sim.sensors import Camera, StereoCamera
from embodichain.lab.sim.types import EnvObs
from embodichain.lab.gym.envs.managers.cfg import SceneEntityCfg
from embodichain.lab.gym.envs.managers.events import resolve_dict
from embodichain.lab.gym.envs.managers import Functor, FunctorCfg
from embodichain.utils import logger
from embodichain.utils.math import quat_from_matrix, euler_xyz_from_quat

if TYPE_CHECKING:
    from embodichain.lab.gym.envs import EmbodiedEnv



def symmetric_gripper_qpos(env: "EmbodiedEnv", data: torch.Tensor, joint_ids: Sequence[int]) -> torch.Tensor:
    """Gripper state as the opening between both fingers (modify functor on ``robot/qpos``, put it before the
    normalisation of the same columns).

    ``robot/qpos`` only carries the first finger joint of each gripper (the mimic finger is removed), and the simulated
    fingers are driven independently: a grasp that ends off-centre gives ``2 * q_first`` instead of the real opening (the
    real gripper is coupled and reports the distance between the fingers; e.g. a 51 mm milk carton read 0.41 instead
    of 0.52 in the 11-12 handle_basket trials). For every column in ``joint_ids`` this writes the mean of all finger
    joints of that gripper, each normalised by its own limits and mapped back to the first finger's range, so the
    normalised value equals the opening / full opening. With both fingers symmetric the value is unchanged."""
    robot = env.robot
    q = robot.get_qpos()
    lim = robot.body_data.qpos_limits
    act = torch.as_tensor(env.active_joint_ids, device=data.device)
    groups = []
    for part in getattr(robot, "control_parts", {}) or {}:
        if part.endswith("_eef"):
            groups.append([int(i) for i in robot.get_joint_ids(part)])
    if not groups:
        groups = [[int(i) for i in robot.get_joint_ids(f"{s}_eef")] for s in ("left", "right")]
    for col in joint_ids:
        aid = int(act[col])
        grp = next((g for g in groups if aid in g), None)
        if grp is None or len(grp) < 2:
            continue
        lo, hi = lim[:, grp, 0], lim[:, grp, 1]
        u = ((q[:, grp] - lo) / (hi - lo)).mean(dim=1)
        data[:, col] = (lim[:, aid, 0] + u * (lim[:, aid, 1] - lim[:, aid, 0])).to(data.dtype)
    return data
