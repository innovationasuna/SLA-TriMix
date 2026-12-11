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
import numpy as np
import os
import random
import json
import math

from copy import deepcopy
from typing import TYPE_CHECKING, List, Tuple, Dict

from embodichain.lab.sim.objects import (
    Light,
    RigidObject,
    RigidObjectGroup,
    Articulation,
    Robot,
)
from embodichain.lab.gym.envs.managers.events import resolve_uids
from embodichain.lab.sim import VisualMaterialCfg
from embodichain.lab.sim.cfg import RigidObjectCfg, ArticulationCfg
from embodichain.lab.sim.shapes import MeshCfg
from embodichain.lab.gym.envs.managers.cfg import SceneEntityCfg
from embodichain.lab.gym.envs.managers import Functor, FunctorCfg
from embodichain.utils.module_utils import find_function_from_modules
from embodichain.utils.string import remove_regex_chars, resolve_matching_names
from embodichain.utils.file import get_all_files_in_directory
from embodichain.utils.math import (
    sample_uniform,
    pose_inv,
    matrix_from_euler,
    matrix_from_quat,
    xyz_quat_to_4x4_matrix,
    trans_matrix_to_xyz_quat,
)
from embodichain.utils import logger
from embodichain.data import get_data_path

if TYPE_CHECKING:
    from embodichain.lab.gym.envs import EmbodiedEnv


def print_articulation_attrs(
    env: EmbodiedEnv,
    env_ids: torch.Tensor | None,
    entity_cfg: SceneEntityCfg,
) -> None:
    """Print runtime physical attributes of a loaded articulation.

    This reads values from physics bodies after loading, not from configuration files.
    """

    asset = env.sim.get_asset(entity_cfg.uid)
    if asset is None:
        logger.log_error(
            f"Cannot print articulation attrs: asset '{entity_cfg.uid}' not found."
        )
        return

    if not isinstance(asset, Articulation):
        logger.log_warning(
            f"Asset '{entity_cfg.uid}' is type {type(asset)}, not Articulation. Skipping."
        )
        return

    runtime_attrs = {}
    getter_names = [
        "get_mass",
        "get_static_friction",
        "get_dynamic_friction",
        "get_restitution",
        "get_linear_damping",
        "get_angular_damping",
        "get_contact_offset",
        "get_rest_offset",
        "get_max_depenetration_velocity",
    ]

    def _to_python_scalar(val):
        if isinstance(val, torch.Tensor):
            if val.numel() == 1:
                return float(val.detach().cpu().item())
            return val.detach().cpu().tolist()
        if isinstance(val, np.ndarray):
            if val.size == 1:
                return float(val.item())
            return val.tolist()
        if isinstance(val, (int, float, bool, str)):
            return val
        return str(val)

    try:
        first_entity = asset._entities[0]
        if hasattr(first_entity, "get_link_names") and hasattr(first_entity, "get_physical_body"):
            for link_name in first_entity.get_link_names():
                body = first_entity.get_physical_body(link_name)
                runtime_attrs[link_name] = {}
                for getter_name in getter_names:
                    getter = getattr(body, getter_name, None)
                    if callable(getter):
                        try:
                            runtime_attrs[link_name][getter_name] = _to_python_scalar(
                                getter()
                            )
                        except Exception as exc:
                            runtime_attrs[link_name][getter_name] = (
                                f"<error: {exc}>"
                            )

                # Fallback: if no known getter is available, inspect all no-arg get_* methods.
                if len(runtime_attrs[link_name]) == 0:
                    for attr_name in dir(body):
                        if not attr_name.startswith("get_"):
                            continue
                        getter = getattr(body, attr_name, None)
                        if callable(getter):
                            try:
                                runtime_attrs[link_name][attr_name] = _to_python_scalar(
                                    getter()
                                )
                            except TypeError:
                                continue
                            except Exception as exc:
                                runtime_attrs[link_name][attr_name] = (
                                    f"<error: {exc}>"
                                )

        try:
            stiffness, damping, max_effort, max_velocity, friction = asset.get_joint_drive()
            runtime_attrs["__joint_drive__"] = {
                "stiffness": stiffness[0].detach().cpu().tolist(),
                "damping": damping[0].detach().cpu().tolist(),
                "max_effort": max_effort[0].detach().cpu().tolist(),
                "max_velocity": max_velocity[0].detach().cpu().tolist(),
                "friction": friction[0].detach().cpu().tolist(),
            }
        except Exception as exc:
            runtime_attrs["__joint_drive__"] = {"error": str(exc)}
    except Exception as exc:
        logger.log_warning(
            f"[DEBUG][Articulation:{entity_cfg.uid}] runtime physical query failed: {exc}"
        )

    if len(runtime_attrs) == 0:
        logger.log_warning(
            f"[DEBUG][Articulation:{entity_cfg.uid}] no runtime physical attributes were collected."
        )
        return

    # Explicitly print mass for every link as requested.
    total_mass = 0.0
    has_mass = False
    for link_name, attr_dict in runtime_attrs.items():
        if not isinstance(attr_dict, dict):
            continue
        if "get_mass" in attr_dict:
            has_mass = True
            if isinstance(attr_dict["get_mass"], (int, float)):
                total_mass += float(attr_dict["get_mass"])
            logger.log_info(
                f"[DEBUG][Articulation:{entity_cfg.uid}] {link_name}.mass = {attr_dict['get_mass']}",
                color="green",
            )

    if has_mass:
        logger.log_info(
            f"[DEBUG][Articulation:{entity_cfg.uid}] total_mass = {total_mass}",
            color="green",
        )

    logger.log_info(
        f"[DEBUG][Articulation:{entity_cfg.uid}] runtime physical attrs:\n{json.dumps(runtime_attrs, indent=2, default=str)}",
        color="green",
    )


def set_articulation_visual_material(
    env: EmbodiedEnv,
    env_ids: torch.Tensor | None,
    entity_cfg: SceneEntityCfg,
    mat_cfg: VisualMaterialCfg | Dict,
) -> None:
    """Set an articulation's visual material deterministically."""

    asset = env.sim.get_asset(entity_cfg.uid)
    if asset is None:
        logger.log_error(
            f"Cannot set articulation material: asset '{entity_cfg.uid}' not found."
        )
        return

    if not isinstance(asset, (Articulation, Robot)):
        logger.log_warning(
            f"Asset '{entity_cfg.uid}' is type {type(asset)}, not Articulation. Skipping material set."
        )
        return

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    if isinstance(mat_cfg, dict):
        mat_cfg = VisualMaterialCfg.from_dict(mat_cfg)

    mat_cfg = deepcopy(mat_cfg)
    if not mat_cfg.uid or mat_cfg.uid == "default_mat":
        mat_cfg.uid = f"{entity_cfg.uid}_mat"

    link_names = entity_cfg.link_names
    if link_names is not None:
        _, link_names = resolve_matching_names(link_names, asset.link_names)

    mat = env.sim.create_visual_material(mat_cfg)
    asset.set_visual_material(mat, env_ids=env_ids, link_names=link_names)



def visualize_collision_bodies(
    env: EmbodiedEnv,
    env_ids: torch.Tensor | None,
    entity_uids: list[str] | str,
    visible: bool = True,
    rgba: list[float] | tuple[float, float, float, float] | None = None,
    link_names_map: Dict[str, List[str]] | None = None,
    control_part_map: Dict[str, str] | None = None,
):
    """Toggle collision-body rendering for selected entities.

    Args:
        entity_uids: Entity uid list or alias string (e.g. "all_objects").
        visible: Whether to show collision bodies.
        rgba: Optional RGBA color for collision-body visualization.
        link_names_map: Optional articulation link-name mapping by uid.
        control_part_map: Optional robot control-part mapping by uid.
    """
    resolved_uids = resolve_uids(env, entity_uids)
    link_names_map = {} if link_names_map is None else link_names_map
    control_part_map = {} if control_part_map is None else control_part_map

    for uid in resolved_uids:
        asset = env.sim.get_asset(uid)
        if asset is None:
            logger.log_warning(
                f"Cannot visualize collision body: asset '{uid}' not found."
            )
            continue

        if isinstance(asset, (RigidObject, RigidObjectGroup)):
            asset.set_physical_visible(visible=visible, rgba=rgba)
        elif isinstance(asset, Articulation):
            asset.set_physical_visible(visible, link_names_map.get(uid, None), rgba)
        elif isinstance(asset, Robot):
            asset.set_physical_visible(visible, control_part_map.get(uid, None), rgba)
        else:
            logger.log_warning(
                f"Asset '{uid}' with type {type(asset)} does not support collision-body visualization."
            )


def set_articulation_has_gravity(
    env: EmbodiedEnv,
    env_ids: torch.Tensor | None,
    entity_cfg: SceneEntityCfg,
    has_gravity: bool = False,
    link_names: List[str] | str | None = None,
) -> None:
    """Set gravity on/off for every physical link of an articulation or robot."""

    if isinstance(entity_cfg, dict):
        entity_cfg = SceneEntityCfg(**entity_cfg)

    asset = env.sim.get_asset(entity_cfg.uid)
    if asset is None:
        logger.log_error(
            f"Cannot set gravity: asset '{entity_cfg.uid}' not found."
        )
        return

    if not isinstance(asset, (Articulation, Robot)):
        logger.log_warning(
            f"Asset '{entity_cfg.uid}' is type {type(asset)}, not Articulation/Robot. Skipping gravity set."
        )
        return

    entities = getattr(asset, "_entities", [])
    if len(entities) == 0:
        logger.log_warning(
            f"Asset '{entity_cfg.uid}' has no loaded entities. Skipping gravity set."
        )
        return

    if env_ids is None:
        target_env_ids = list(range(len(entities)))
    elif isinstance(env_ids, slice):
        target_env_ids = list(range(len(entities)))[env_ids]
    elif isinstance(env_ids, torch.Tensor):
        target_env_ids = [int(idx) for idx in env_ids.detach().cpu().flatten().tolist()]
    elif isinstance(env_ids, int):
        target_env_ids = [env_ids]
    else:
        target_env_ids = [int(idx) for idx in env_ids]

    requested_link_names = link_names if link_names is not None else entity_cfg.link_names
    if requested_link_names is None:
        resolved_link_names = list(entities[0].get_link_names())
    else:
        _, resolved_link_names = resolve_matching_names(
            requested_link_names,
            asset.link_names,
        )

    for env_idx in target_env_ids:
        if env_idx < 0 or env_idx >= len(entities):
            logger.log_warning(
                f"Cannot set gravity for '{entity_cfg.uid}': env index {env_idx} is out of range."
            )
            continue

        entity = entities[env_idx]
        for link_name in resolved_link_names:
            try:
                attr = entity.get_physical_attr(link_name)
                attr.has_gravity = bool(has_gravity)
                entity.set_physical_attr(attr, link_name)
            except Exception as exc:
                logger.log_warning(
                    f"Failed to set gravity={has_gravity} for '{entity_cfg.uid}/{link_name}' in env {env_idx}: {exc}"
                )


def visualize_affordance_pose(
    env: EmbodiedEnv,
    env_ids: torch.Tensor | None,
    pose_key: str,
    marker_name: str = "debug_pose_marker",
    axis_size: float = 0.003,
    axis_len: float = 0.06,
    arena_index: int = 0,
    remove_old: bool = True,
):
    """Visualize a 4x4 pose from env.affordance_datas in the simulation window.

    This is useful for debugging generated affordance poses in preview/video rendering.
    """
    from embodichain.lab.sim.cfg import MarkerCfg

    pose = env.affordance_datas.get(pose_key, None)
    if pose is None:
        logger.log_warning(
            f"Cannot visualize pose: key '{pose_key}' not found in env.affordance_datas."
        )
        return

    if isinstance(pose, torch.Tensor):
        pose_np = pose.detach().cpu().numpy()
    else:
        pose_np = np.asarray(pose)

    # Use the first env pose if batched as (N, 4, 4).
    if pose_np.ndim == 3:
        pose_np = pose_np[0]

    if pose_np.shape != (4, 4):
        logger.log_warning(
            f"Cannot visualize pose key '{pose_key}': expected shape (4, 4), got {pose_np.shape}."
        )
        return

    marker_storage_name = (
        f"{marker_name}_{arena_index}" if arena_index >= 0 else marker_name
    )
    if remove_old:
        marker_map = getattr(env.sim, "_markers", None)
        if isinstance(marker_map, dict) and marker_storage_name in marker_map:
            env.sim.remove_marker(marker_storage_name)

    env.sim.draw_marker(
        cfg=MarkerCfg(
            name=marker_name,
            marker_type="axis",
            axis_xpos=pose_np,
            axis_size=axis_size,
            axis_len=axis_len,
            arena_index=arena_index,
        )
    )


def visualize_rigid_body_pose(
    env: EmbodiedEnv,
    env_ids: torch.Tensor | None,
    entity_cfg: SceneEntityCfg,
    marker_name: str = "debug_rigid_pose_marker",
    axis_size: float = 0.003,
    axis_len: float = 0.06,
    arena_index: int = 0,
    remove_old: bool = True,
):
    """Visualize a rigid body's coordinate frame as an axis marker.

    This can be used in reset/interval events to keep rendering a rigid body pose.
    """
    from embodichain.lab.sim.cfg import MarkerCfg

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)

    if isinstance(entity_cfg, dict):
        entity_cfg = SceneEntityCfg(**entity_cfg)

    asset = env.sim.get_asset(entity_cfg.uid)
    if not isinstance(asset, RigidObject):
        logger.log_warning(
            f"visualize_rigid_body_pose only supports RigidObject. Got uid='{entity_cfg.uid}', type={type(asset)}."
        )
        return

    if len(env_ids) == 0:
        logger.log_warning("No env_ids provided for visualize_rigid_body_pose.")
        return

    pose = asset.get_local_pose(to_matrix=True)[env_ids, :]
    pose_np = pose.detach().cpu().numpy() if isinstance(pose, torch.Tensor) else np.asarray(pose)

    marker_storage_name = (
        f"{marker_name}_{arena_index}" if arena_index >= 0 else marker_name
    )
    if remove_old:
        marker_map = getattr(env.sim, "_markers", None)
        if isinstance(marker_map, dict) and marker_storage_name in marker_map:
            env.sim.remove_marker(marker_storage_name)

    if arena_index >= 0:
        env_ids_list = env_ids.detach().cpu().tolist()
        if arena_index in env_ids_list:
            pose_np = pose_np[env_ids_list.index(arena_index)]
        else:
            pose_np = pose_np[0]
            logger.log_warning(
                f"Arena index {arena_index} not found in env_ids {env_ids_list}. Using first env pose."
            )

    env.sim.draw_marker(
        cfg=MarkerCfg(
            name=marker_name,
            marker_type="axis",
            axis_xpos=pose_np,
            axis_size=axis_size,
            axis_len=axis_len,
            arena_index=arena_index,
        )
    )


def _cfg_get(cfg, key: str, default=None):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _iter_event_cfgs(events_cfg):
    if events_cfg is None:
        return []
    if isinstance(events_cfg, dict):
        return list(events_cfg.items())
    if hasattr(events_cfg, "items"):
        return list(events_cfg.items())
    if hasattr(events_cfg, "__dict__"):
        return list(vars(events_cfg).items())
    return []


def _callable_name(func) -> str:
    if isinstance(func, str):
        return func.rsplit(".", 1)[-1]
    return getattr(func, "__name__", func.__class__.__name__)


def _resolve_entity_uid(entity_cfg=None, uid: str | None = None) -> str | None:
    if uid is not None:
        return uid
    if entity_cfg is None:
        return None
    if isinstance(entity_cfg, str):
        return entity_cfg
    if isinstance(entity_cfg, dict):
        return entity_cfg.get("uid", None)
    return getattr(entity_cfg, "uid", None)


def _resolve_entity_uids_from_params(params) -> list[str]:
    uids = []
    single_uid = _resolve_entity_uid(_cfg_get(params, "entity_cfg", None))
    if single_uid is not None:
        uids.append(single_uid)

    entity_cfgs = _cfg_get(params, "entity_cfgs", None)
    if entity_cfgs is None:
        return uids
    if isinstance(entity_cfgs, (str, dict, SceneEntityCfg)):
        entity_cfgs = [entity_cfgs]

    for entity_cfg in entity_cfgs:
        uid = _resolve_entity_uid(entity_cfg)
        if uid is not None:
            uids.append(uid)
    return uids


def _normalize_event_env_ids(
    env: EmbodiedEnv,
    env_ids: torch.Tensor | slice | list[int] | tuple[int, ...] | None,
) -> torch.Tensor:
    if env_ids is None:
        return torch.arange(env.num_envs, dtype=torch.long, device=env.device)
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, dtype=torch.long, device=env.device)[env_ids]
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(device=env.device, dtype=torch.long)
    return torch.as_tensor(env_ids, dtype=torch.long, device=env.device)


def _as_scene_entity_cfgs(
    entity_cfgs: List[SceneEntityCfg] | List[Dict] | None = None,
    entity_cfg: SceneEntityCfg | Dict | None = None,
    entity_uids: List[str] | str | None = None,
) -> list[SceneEntityCfg]:
    if entity_cfgs is None:
        if entity_cfg is not None:
            entity_cfgs = [entity_cfg]
        elif entity_uids is not None:
            if isinstance(entity_uids, str):
                entity_uids = [entity_uids]
            entity_cfgs = [SceneEntityCfg(uid=uid) for uid in entity_uids]
        else:
            logger.log_error(
                "randomize_entity_root_pose_group requires entity_cfgs, entity_cfg, or entity_uids."
            )

    resolved_cfgs = []
    for cfg in entity_cfgs:
        if isinstance(cfg, SceneEntityCfg):
            resolved_cfgs.append(cfg)
        elif isinstance(cfg, dict):
            resolved_cfgs.append(SceneEntityCfg(**cfg))
        elif isinstance(cfg, str):
            resolved_cfgs.append(SceneEntityCfg(uid=cfg))
        else:
            logger.log_error(f"Unsupported entity cfg type: {type(cfg)}.")
    return resolved_cfgs


def _get_asset_initial_root_pose(
    env: EmbodiedEnv,
    asset: RigidObject | Articulation,
    env_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_instance = len(env_ids)
    asset_cfg = getattr(asset, "cfg", None)
    init_pos = getattr(asset_cfg, "init_pos", None)
    init_rot = getattr(asset_cfg, "init_rot", None)

    if init_pos is not None and init_rot is not None:
        init_pos = torch.as_tensor(init_pos, dtype=torch.float32, device=env.device)
        if init_pos.ndim == 1:
            init_pos = init_pos.unsqueeze(0).repeat(num_instance, 1)
        else:
            init_pos = init_pos[env_ids]

        init_rot = torch.as_tensor(init_rot, dtype=torch.float32, device=env.device)
        if init_rot.ndim == 1:
            init_rot = init_rot.unsqueeze(0).repeat(num_instance, 1)
        else:
            init_rot = init_rot[env_ids]
        init_rot = matrix_from_euler(init_rot * torch.pi / 180.0)
        return init_pos, init_rot

    current_pose = asset.get_local_pose()[env_ids]
    if current_pose.ndim == 2 and current_pose.shape[-1] == 7:
        return current_pose[:, :3], matrix_from_quat(current_pose[:, 3:7])
    if current_pose.ndim == 3 and current_pose.shape[-2:] == (4, 4):
        return current_pose[:, :3, 3], current_pose[:, :3, :3]

    logger.log_error(
        f"Cannot infer root pose for asset '{asset.cfg.uid}' from cfg or current pose."
    )


def set_articulation_joint_positions(
    env: EmbodiedEnv,
    env_ids: torch.Tensor | None,
    entity_cfg: SceneEntityCfg,
    joint_positions: List[float],
    joint_ids: List[int] | None = None,
    physics_update_step_before: int = 0,
) -> None:
    """Set articulation joint positions and targets, then clear dynamics."""
    env_ids = _normalize_event_env_ids(env, env_ids)
    articulation = env.sim.get_articulation(entity_cfg.uid)
    if articulation is None:
        logger.log_error(f"Articulation '{entity_cfg.uid}' not found.")
        return

    if physics_update_step_before > 0:
        env.sim.update(step=physics_update_step_before)

    qpos = torch.as_tensor(
        joint_positions, dtype=torch.float32, device=env.device
    ).unsqueeze(0).repeat(len(env_ids), 1)
    articulation.set_qpos(qpos, joint_ids=joint_ids, env_ids=env_ids, target=False)
    articulation.set_qpos(qpos, joint_ids=joint_ids, env_ids=env_ids, target=True)
    articulation.clear_dynamics(env_ids=env_ids)


def randomize_articulation_body_scale(
    env: EmbodiedEnv,
    env_ids: torch.Tensor | None,
    entity_cfg: SceneEntityCfg,
    scale_range: Tuple[float, float] = (0.8, 1.2),
    store_as: str | None = None,
) -> None:
    """Scale an articulation uniformly by a factor drawn from ``U(scale_range)`` at each reset.

    The new scale applies to both the visual and the collision shapes; joint limits (e.g. a button's travel)
    are not scaled. Use ``scale_range`` [lo, hi] to tune the range, with lo == hi for a fixed scale.
    If ``store_as`` is set, the factor of env 0 is stored as ``env.<store_as>`` (for experts whose targets must
    follow the object size) and the factors of all envs as ``env.<store_as>_all``.
    """
    env_ids = _normalize_event_env_ids(env, env_ids)
    articulation = env.sim.get_articulation(entity_cfg.uid)
    if articulation is None:
        logger.log_error(f"Articulation '{entity_cfg.uid}' not found.")
        return
    lo, hi = float(scale_range[0]), float(scale_range[1])
    if lo <= 0.0 or hi < lo:
        logger.log_error(f"Invalid scale_range {scale_range}: need 0 < lo <= hi.")
    scales = sample_uniform(
        lower=torch.tensor(lo), upper=torch.tensor(hi), size=(len(env_ids),)
    )
    all_scales = list(getattr(env, f"{store_as}_all", None) or [1.0] * env.num_envs)
    for i, env_id in enumerate(env_ids.tolist()):
        scale = float(scales[i])
        articulation._entities[env_id].set_body_scale(scale, scale, scale)
        all_scales[env_id] = scale
    if store_as:
        setattr(env, f"{store_as}_all", all_scales)
        setattr(env, store_as, all_scales[0])
    logger.log_info(
        f"Scaled '{entity_cfg.uid}' to {[round(all_scales[i], 4) for i in env_ids.tolist()]}."
    )


def randomize_entity_root_pose_group(
    env: EmbodiedEnv,
    env_ids: torch.Tensor | None,
    entity_cfgs: List[SceneEntityCfg] | List[Dict] | None = None,
    entity_cfg: SceneEntityCfg | Dict | None = None,
    entity_uids: List[str] | str | None = None,
    position_range: tuple[list[float], list[float]] | None = None,
    rotation_range: tuple[list[float], list[float]] | None = None,
    relative_position: bool = True,
    relative_rotation: bool = True,
    physics_update_step: int = -1,
) -> None:
    """Randomize multiple entity root poses with one shared sampled offset.

    The same sampled translation and Euler-angle rotation are reused for every
    entity in ``entity_cfgs``. This keeps paired objects, such as a visual
    background and its physical drawer, aligned during domain randomization.
    ``RigidObject`` and ``Articulation`` assets are supported.
    """
    env_ids = _normalize_event_env_ids(env, env_ids)
    entity_cfgs = _as_scene_entity_cfgs(
        entity_cfgs=entity_cfgs,
        entity_cfg=entity_cfg,
        entity_uids=entity_uids,
    )

    num_instance = len(env_ids)
    if num_instance == 0 or len(entity_cfgs) == 0:
        return

    pos_sample = None
    if position_range is not None:
        pos_sample = sample_uniform(
            lower=torch.tensor(position_range[0], dtype=torch.float32, device=env.device),
            upper=torch.tensor(position_range[1], dtype=torch.float32, device=env.device),
            size=(num_instance, 3),
            device=env.device,
        )

    rot_sample = None
    if rotation_range is not None:
        rot_euler = (
            sample_uniform(
                lower=torch.tensor(rotation_range[0], dtype=torch.float32, device=env.device),
                upper=torch.tensor(rotation_range[1], dtype=torch.float32, device=env.device),
                size=(num_instance, 3),
                device=env.device,
            )
            * torch.pi
            / 180.0
        )
        rot_sample = matrix_from_euler(rot_euler)

    changed = False
    for cfg in entity_cfgs:
        asset = env.sim.get_asset(cfg.uid)
        if not isinstance(asset, (RigidObject, Articulation)):
            logger.log_warning(
                f"randomize_entity_root_pose_group only supports RigidObject or "
                f"Articulation. Got uid='{cfg.uid}', type={type(asset)}. Skipping."
            )
            continue

        init_pos, init_rot = _get_asset_initial_root_pose(env, asset, env_ids)

        pose = (
            torch.eye(4, dtype=torch.float32, device=env.device)
            .unsqueeze(0)
            .repeat(num_instance, 1, 1)
        )
        pose[:, :3, 3] = init_pos
        pose[:, :3, :3] = init_rot

        if pos_sample is not None:
            pose[:, :3, 3] = init_pos + pos_sample if relative_position else pos_sample
        if rot_sample is not None:
            pose[:, :3, :3] = (
                torch.bmm(init_rot, rot_sample) if relative_rotation else rot_sample
            )

        asset.set_local_pose(pose, env_ids=env_ids)
        asset.clear_dynamics(env_ids=env_ids)
        changed = True

    if changed and physics_update_step > 0:
        env.sim.update(step=physics_update_step)


def _find_entity_position_randomization_event(
    env: EmbodiedEnv,
    uid: str,
):
    randomization_func_names = {
        "randomize_rigid_object_pose",
        "randomize_articulation_root_pose",
        "randomize_entity_root_pose_group",
    }
    events_cfg = getattr(env.cfg, "events", None)

    matches = []
    for event_name, event_cfg in _iter_event_cfgs(events_cfg):
        func_name = _callable_name(_cfg_get(event_cfg, "func", None))
        if func_name not in randomization_func_names:
            continue
        params = _cfg_get(event_cfg, "params", {}) or {}
        event_uids = _resolve_entity_uids_from_params(params)
        if uid is not None and uid not in event_uids:
            continue
        if _cfg_get(params, "position_range", None) is None:
            continue
        matches.append((event_name, event_cfg, params))

    if len(matches) > 1:
        match_names = [name for name, _, _ in matches]
        logger.log_warning(
            f"Found multiple position randomization events for uid='{uid}'. "
            f"Using first matched event '{matches[0][0]}'. Matched events: {match_names}."
        )
    return matches[0] if matches else None


def _get_entity_init_position(
    env: EmbodiedEnv,
    uid: str,
    arena_index: int = 0,
) -> torch.Tensor:
    asset = env.sim.get_asset(uid)
    if asset is None:
        logger.log_error(f"Cannot visualize position range: asset '{uid}' not found.")

    asset_cfg = getattr(asset, "cfg", None)
    init_pos = getattr(asset_cfg, "init_pos", None)
    if init_pos is not None:
        return torch.as_tensor(init_pos, dtype=torch.float32, device=env.device)

    try:
        pose = asset.get_local_pose(to_matrix=True)
        if isinstance(pose, torch.Tensor):
            pose = pose[min(max(arena_index, 0), pose.shape[0] - 1)]
            return pose[:3, 3].to(device=env.device, dtype=torch.float32)
    except TypeError:
        pass

    pose = asset.get_local_pose()
    if isinstance(pose, torch.Tensor):
        pose = pose[min(max(arena_index, 0), pose.shape[0] - 1)]
        return pose[:3].to(device=env.device, dtype=torch.float32)

    pose = np.asarray(pose)
    if pose.ndim == 3 and pose.shape[-2:] == (4, 4):
        index = min(max(arena_index, 0), pose.shape[0] - 1)
        return torch.as_tensor(pose[index, :3, 3], dtype=torch.float32, device=env.device)
    if pose.ndim == 2 and pose.shape[-1] >= 3:
        index = min(max(arena_index, 0), pose.shape[0] - 1)
        return torch.as_tensor(pose[index, :3], dtype=torch.float32, device=env.device)

    logger.log_error(
        f"Cannot infer init position for uid='{uid}' from asset cfg or current pose."
    )


def _make_position_range_corner_points(
    low: torch.Tensor,
    high: torch.Tensor,
    table_height: float,
    include_center: bool = False,
) -> torch.Tensor:
    bbox_low = torch.minimum(low, high)
    bbox_high = torch.maximum(low, high)
    z_value = torch.as_tensor(table_height, dtype=bbox_low.dtype, device=bbox_low.device)
    values = [
        [bbox_low[0], bbox_high[0]],
        [bbox_low[1], bbox_high[1]],
        [z_value],
    ]

    corners = []
    seen = set()
    for x in values[0]:
        for y in values[1]:
            for z in values[2]:
                point = torch.stack([x, y, z])
                key = tuple(round(float(v), 8) for v in point.detach().cpu().tolist())
                if key in seen:
                    continue
                seen.add(key)
                corners.append(point)

    if include_center:
        center = torch.stack(
            [
                (bbox_low[0] + bbox_high[0]) * 0.5,
                (bbox_low[1] + bbox_high[1]) * 0.5,
                z_value,
            ]
        )
        key = tuple(round(float(v), 8) for v in center.detach().cpu().tolist())
        if key not in seen:
            corners.append(center)

    return torch.stack(corners, dim=0)


def visualize_entity_position_range(
    env: EmbodiedEnv,
    env_ids: torch.Tensor | None,
    uid: str,
    table_height: float,
    marker_name: str | None = None,
    axis_size: float = 0.003,
    axis_len: float = 0.05,
    corner_mode: str = "xy",
    include_center: bool = False,
    arena_index: int = 0,
    remove_old: bool = True,
    verbose: bool = False,
):
    """Visualize the configured position-randomization range for a rigid/articulation uid.

    The function only needs a uid. It searches env.cfg.events for the first matching
    randomize_rigid_object_pose/randomize_articulation_root_pose event, reads its
    position_range and relative_position flag, and draws axes at the XY corners of
    the actual sampled range. The marker z position is always table_height. When
    relative_position is true, the configured offset range is added to the asset's
    initial position before extracting the XY bounds.
    """
    from embodichain.lab.sim.cfg import MarkerCfg

    _ = env_ids
    _ = corner_mode

    matched_event = _find_entity_position_randomization_event(env=env, uid=uid)
    if matched_event is None:
        logger.log_error(
            f"Cannot visualize position range for uid='{uid}': no matching "
            "randomize_rigid_object_pose/randomize_articulation_root_pose event with "
            "position_range was found in env.cfg.events."
        )

    event_name, _, params = matched_event
    position_range = _cfg_get(params, "position_range", None)
    relative_position = bool(_cfg_get(params, "relative_position", True))

    asset = env.sim.get_asset(uid)
    if not isinstance(asset, (RigidObject, Articulation)):
        logger.log_warning(
            f"Position range visualization supports RigidObject or Articulation. "
            f"Got uid='{uid}', type={type(asset)}."
        )
        return None

    range_tensor = torch.as_tensor(
        position_range, dtype=torch.float32, device=env.device
    )
    if range_tensor.shape != (2, 3):
        logger.log_error(
            f"position_range for uid='{uid}' must have shape (2, 3), got {tuple(range_tensor.shape)}."
        )

    low = range_tensor[0]
    high = range_tensor[1]
    if relative_position:
        base_pos = _get_entity_init_position(
            env=env,
            uid=uid,
            arena_index=arena_index,
        )
        low = low + base_pos
        high = high + base_pos

    points = _make_position_range_corner_points(
        low=low,
        high=high,
        table_height=table_height,
        include_center=include_center,
    )

    poses = torch.eye(4, dtype=torch.float32, device=env.device).unsqueeze(0)
    poses = poses.repeat(points.shape[0], 1, 1)
    poses[:, :3, 3] = points

    if marker_name is None:
        marker_name = f"{uid}_position_range_axis"

    marker_storage_name = (
        f"{marker_name}_{arena_index}" if arena_index >= 0 else marker_name
    )
    if remove_old:
        marker_map = getattr(env.sim, "_markers", None)
        if isinstance(marker_map, dict) and marker_storage_name in marker_map:
            env.sim.remove_marker(marker_storage_name)

    if verbose:
        event_part = f" from event '{event_name}'" if event_name is not None else ""
        logger.log_info(
            f"Visualizing position range for uid='{uid}'{event_part}: "
            f"low={low.detach().cpu().tolist()}, high={high.detach().cpu().tolist()}, "
            f"table_height={table_height}, corner_count={points.shape[0]}",
            color="green",
        )

    return env.sim.draw_marker(
        cfg=MarkerCfg(
            name=marker_name,
            marker_type="axis",
            axis_xpos=poses.detach().cpu().numpy(),
            axis_size=axis_size,
            axis_len=axis_len,
            arena_index=arena_index,
        )
    )

#####Distractor库实现##############################
class replace_distractor_slots_from_library(Functor):
    """Replace distractor slots with random assets from a library on each reset.

    This functor is designed for rapid dataset curation where distractor assets can be
    swapped every episode. It pre-loads all assets during initialization, keeps them
    hidden below the table, and only moves two selected assets into the visible slots
    on each call to avoid dynamic remove/add that causes GPU sync issues.
    """

    def __init__(self, cfg: FunctorCfg, env: EmbodiedEnv):
        super().__init__(cfg, env)

        self._asset_paths = self._load_asset_paths(cfg.params)
        if len(self._asset_paths) == 0:
            logger.log_error(
                "No distractor assets found. Please check library_index_path/folder_path and filters."
            )
        self._hide_position = tuple(cfg.params.get("hide_position", [0.0, 0.0, -20.0]))
        self._hide_spacing = float(cfg.params.get("hide_spacing", 0.5))
        self._disable_hidden_collisions = bool(
            cfg.params.get("disable_hidden_collisions", True)
        )
        self._toggle_visibility_on_reset = bool(
            cfg.params.get("toggle_visibility_on_reset", False)
        )
        self._pool_uids: list[str] = []
        self._slot_uids = self._resolve_slot_uids(cfg.params.get("entity_cfgs", []))

        self._preload_asset_pool(env, cfg.params)
        self._hide_scene_objects(
            env,
            self._pool_uids,
            update_visibility=self._toggle_visibility_on_reset,
        )
        self._hide_scene_objects(env, self._slot_uids, update_visibility=True)

    def _resolve_slot_uids(self, entity_cfgs: List[SceneEntityCfg] | List[Dict]) -> list[str]:
        uids = []
        for entity_cfg in entity_cfgs:
            if isinstance(entity_cfg, dict):
                uid = entity_cfg.get("uid", None)
            else:
                uid = getattr(entity_cfg, "uid", None)
            if uid is not None:
                uids.append(uid)
        return uids

    def _resolve_local_or_data_path(self, path: str) -> str:
        if os.path.isabs(path):
            return path

        # Try data registry resolution first, then workspace-relative fallback.
        try:
            return get_data_path(path)
        except Exception:
            return os.path.abspath(path)

    def _get_hidden_pose(
        self,
        env: EmbodiedEnv,
        env_ids: torch.Tensor,
        hide_index: int = 0,
    ) -> torch.Tensor:
        hidden_pose = torch.zeros((len(env_ids), 7), device=env.device)
        hidden_pose[:, :3] = torch.tensor(
            self._compute_hidden_position(hide_index), device=env.device
        )
        hidden_pose[:, 3] = 1.0
        return hidden_pose

    def _compute_hidden_position(self, hide_index: int = 0) -> tuple[float, float, float]:
        hidden_pos = list(self._hide_position)
        if hide_index > 0 and self._hide_spacing > 0.0:
            grid_index = hide_index - 1
            hidden_pos[0] += (grid_index % 8 + 1) * self._hide_spacing
            hidden_pos[1] += (grid_index // 8) * self._hide_spacing
        return tuple(hidden_pos)

    def _set_collision_enabled(
        self,
        obj: RigidObject,
        env: EmbodiedEnv,
        env_ids: torch.Tensor,
        enabled: bool | torch.Tensor,
    ) -> None:
        if not self._disable_hidden_collisions or not hasattr(obj, "enable_collision"):
            return

        if isinstance(enabled, torch.Tensor):
            enable_mask = enabled.to(device=env.device, dtype=torch.bool)
        else:
            enable_mask = torch.full(
                (len(env_ids),), bool(enabled), dtype=torch.bool, device=env.device
            )

        collision_env_ids = (
            env_ids.detach().cpu().tolist()
            if isinstance(env_ids, torch.Tensor)
            else env_ids
        )
        obj.enable_collision(enable_mask, env_ids=collision_env_ids)

    def _hide_scene_objects(
        self,
        env: EmbodiedEnv,
        uids: list[str],
        env_ids: torch.Tensor | None = None,
        update_visibility: bool = False,
    ) -> None:
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)

        for hide_index, uid in enumerate(uids):
            hidden_pose = self._get_hidden_pose(env, env_ids, hide_index=hide_index)
            obj = env.sim.get_rigid_object(uid)
            if obj is None:
                continue
            if update_visibility:
                obj.set_visible(False)
            obj.set_local_pose(hidden_pose, env_ids=env_ids)
            self._set_collision_enabled(obj, env, env_ids, False)
            obj.clear_dynamics(env_ids=env_ids)

    def _preload_asset_pool(self, env: EmbodiedEnv, params: Dict) -> None:
        entity_cfgs = params.get("entity_cfgs", [])
        if len(entity_cfgs) == 0:
            logger.log_error("entity_cfgs must be provided for distractor slots.")

        template_uid = self._slot_uids[0] if len(self._slot_uids) > 0 else None
        if template_uid is None:
            logger.log_error("At least one distractor slot is required as template.")

        template_asset = env.sim.get_asset(template_uid)
        if template_asset is None or not isinstance(template_asset, RigidObject):
            logger.log_error(
                f"Template distractor slot '{template_uid}' must be a RigidObject."
            )

        template_cfg = deepcopy(template_asset.cfg)

        for idx, asset_path in enumerate(self._asset_paths):
            base_name = os.path.splitext(os.path.basename(asset_path))[0]
            pool_uid = f"distractor_pool_{idx:03d}_{base_name}"
            if env.sim.get_asset(pool_uid) is not None:
                logger.log_error(f"Duplicated distractor pool uid generated: {pool_uid}")

            pool_cfg = deepcopy(template_cfg)
            pool_cfg.uid = pool_uid
            pool_cfg.shape.fpath = asset_path
            pool_cfg.init_pos = self._compute_hidden_position(idx)
            pool_cfg.init_rot = (0.0, 0.0, 0.0)

            pool_obj = env.sim.add_rigid_object(cfg=pool_cfg)
            # Keep pool objects renderable and hide them by pose. Repeated
            # visibility toggles can touch native renderer state every reset.
            pool_obj.set_visible(not self._toggle_visibility_on_reset)
            self._pool_uids.append(pool_uid)

    def _load_asset_paths(self, params: Dict) -> list[str]:
        exts = params.get("exts", [".ply", ".obj", ".stl", ".glb", ".gltf"])

        index_path = params.get("library_index_path", None)
        if index_path is not None:
            index_path = self._resolve_local_or_data_path(index_path)
            if not os.path.exists(index_path):
                logger.log_error(f"library_index_path not found: {index_path}")
            with open(index_path, "r", encoding="utf-8") as f:
                payload = json.load(f)

            categories = params.get("categories", None)
            all_categories: Dict[str, list[str]] = payload.get("categories", {})

            if categories is None:
                selected = all_categories
            else:
                selected = {
                    key: value
                    for key, value in all_categories.items()
                    if key in set(categories)
                }

            index_dir = os.path.dirname(index_path)
            asset_paths = []
            for rel_list in selected.values():
                for rel_path in rel_list:
                    abs_path = os.path.join(index_dir, rel_path)
                    if os.path.isfile(abs_path):
                        asset_paths.append(abs_path)

            if len(exts) > 0:
                lower_exts = tuple(ext.lower() for ext in exts)
                asset_paths = [
                    path for path in asset_paths if path.lower().endswith(lower_exts)
                ]

            return sorted(list(set(asset_paths)))

        folder_path = params.get("folder_path", None)
        if folder_path is None:
            logger.log_error("Either library_index_path or folder_path must be provided.")

        folder_path = self._resolve_local_or_data_path(folder_path)
        if not os.path.isdir(folder_path):
            logger.log_error(f"folder_path not found or not a directory: {folder_path}")

        patterns = params.get("patterns", None)
        asset_paths = get_all_files_in_directory(
            folder_path, exts=exts, patterns=patterns
        )
        return sorted(list(set(asset_paths)))

    def _sample_positions(
        self,
        env: EmbodiedEnv,
        env_ids: torch.Tensor,
        position_range: Tuple[List[float], List[float]],
        avoid_uids: list[str],
        min_distance_to_avoid: float,
        max_attempts: int,
    ) -> torch.Tensor:
        num_envs = len(env_ids)
        low = torch.tensor(position_range[0], device=env.device)
        high = torch.tensor(position_range[1], device=env.device)

        pos = sample_uniform(
            lower=low,
            upper=high,
            size=(num_envs, 3),
            device=env.device,
        )

        if len(avoid_uids) == 0 or min_distance_to_avoid <= 0.0:
            return pos

        ref_positions = []
        for uid in avoid_uids:
            asset = env.sim.get_asset(uid)
            if asset is None:
                continue
            ref_positions.append(asset.get_local_pose(to_matrix=True)[env_ids, :2, 3])

        if len(ref_positions) == 0:
            return pos

        threshold2 = float(min_distance_to_avoid) * float(min_distance_to_avoid)
        valid_mask = torch.zeros(num_envs, dtype=torch.bool, device=env.device)

        for _ in range(max_attempts):
            dist_ok = torch.ones(num_envs, dtype=torch.bool, device=env.device)
            for ref_pos in ref_positions:
                delta = pos[..., :2] - ref_pos[..., :2]
                d2 = torch.sum(delta * delta, dim=-1)
                dist_ok = torch.logical_and(dist_ok, d2 >= threshold2)

            valid_mask = torch.logical_or(valid_mask, dist_ok)
            if bool(torch.all(valid_mask)):
                break

            need = (~valid_mask).nonzero(as_tuple=False).squeeze(-1)
            resampled = sample_uniform(
                lower=low,
                upper=high,
                size=(len(need), 3),
                device=env.device,
            )
            pos[need] = resampled

        return pos

    def __call__(
        self,
        env: EmbodiedEnv,
        env_ids: torch.Tensor | None,
        entity_cfgs: List[SceneEntityCfg],
        library_index_path: str | None = None,
        categories: List[str] | None = None,
        folder_path: str | None = None,
        patterns: List[str] | None = None,
        exts: List[str] | None = None,
        position_ranges: List[Tuple[List[float], List[float]]] | None = None,
        appear_probs: List[float] | None = None,
        z_rotation_ranges: List[Tuple[float, float]] | None = None,
        hide_position: List[float] = [0.0, 0.0, -20.0],
        hide_spacing: float = 0.5,
        disable_hidden_collisions: bool = True,
        toggle_visibility_on_reset: bool = False,
        avoid_uids: List[str] | None = None,
        min_distance_to_avoid: float = 0.0,
        max_resample_attempts: int = 20,
        physics_update_step: int = 1,
    ) -> None:
        """Select and position distractor assets from the pre-loaded pool.

        Two assets are sampled without replacement on each reset and moved to the
        configured distractor slot ranges. All other pool objects remain hidden below
        the floor.
        """
        # NOTE: library-related kwargs are resolved during functor init from cfg.params.
        # They are kept in call signature for manager argument validation compatibility.
        _ = (
            library_index_path,
            categories,
            folder_path,
            patterns,
            exts,
            hide_position,
            hide_spacing,
            disable_hidden_collisions,
            toggle_visibility_on_reset,
        )

        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)

        if position_ranges is None:
            logger.log_error("position_ranges must be provided for distractor slots.")

        if appear_probs is None:
            appear_probs = [1.0] * len(entity_cfgs)

        if z_rotation_ranges is None:
            z_rotation_ranges = [(-180.0, 180.0)] * len(entity_cfgs)

        if avoid_uids is None:
            avoid_uids = []

        if (
            len(entity_cfgs) != len(position_ranges)
            or len(entity_cfgs) != len(appear_probs)
            or len(entity_cfgs) != len(z_rotation_ranges)
        ):
            logger.log_error(
                "entity_cfgs/position_ranges/appear_probs/z_rotation_ranges must have same length."
            )

        if len(self._pool_uids) < len(entity_cfgs):
            logger.log_error(
                f"Not enough preloaded distractor assets ({len(self._pool_uids)}) for slots ({len(entity_cfgs)})."
            )

        selected_uids = random.sample(self._pool_uids, k=len(entity_cfgs))

        self._hide_scene_objects(
            env,
            self._pool_uids,
            env_ids=env_ids,
            update_visibility=self._toggle_visibility_on_reset,
        )
        self._hide_scene_objects(
            env,
            self._slot_uids,
            env_ids=env_ids,
            update_visibility=self._toggle_visibility_on_reset,
        )

        for idx, uid in enumerate(selected_uids):
            obj = env.sim.get_rigid_object(uid)
            if obj is None:
                logger.log_error(f"Preloaded distractor asset '{uid}' not found in scene.")
                continue

            appear_prob = float(appear_probs[idx])
            appear_mask = (
                torch.rand(len(env_ids), device=env.device)
                < max(0.0, min(appear_prob, 1.0))
            )

            pos = self._sample_positions(
                env=env,
                env_ids=env_ids,
                position_range=position_ranges[idx],
                avoid_uids=avoid_uids,
                min_distance_to_avoid=min_distance_to_avoid,
                max_attempts=max_resample_attempts,
            )

            yaw_low, yaw_high = z_rotation_ranges[idx]
            yaw = sample_uniform(
                lower=torch.tensor([yaw_low], device=env.device),
                upper=torch.tensor([yaw_high], device=env.device),
                size=(len(env_ids), 1),
                device=env.device,
            )
            yaw = yaw * torch.pi / 180.0

            pose = torch.zeros((len(env_ids), 7), device=env.device)
            pose[:, :3] = pos
            pose[:, 3] = torch.cos(yaw[:, 0] * 0.5)
            pose[:, 6] = torch.sin(yaw[:, 0] * 0.5)

            final_pose = self._get_hidden_pose(env, env_ids, hide_index=idx)
            final_pose[appear_mask] = pose[appear_mask]

            if self._toggle_visibility_on_reset:
                obj.set_visible(True)
            obj.set_local_pose(final_pose, env_ids=env_ids)
            self._set_collision_enabled(obj, env, env_ids, appear_mask)
            obj.clear_dynamics(env_ids=env_ids)

        if physics_update_step > 0:
            env.sim.update(step=physics_update_step)


#######Distractor库实现###############################

##两物体xy坐标同步
def sync_object_xy_position(
    env: EmbodiedEnv,
    env_ids: torch.Tensor | None,
    target_entity_cfg: SceneEntityCfg | Dict | None = None,
    reference_entity_cfg: SceneEntityCfg | Dict | None = None,
    position_offset: list[float] | None = None,
) -> None:
    """Synchronize target object's x,y coordinates to match reference object's x,y.
    
    This is useful for keeping paired objects (like pot and lid) at the same x,y position
    during domain randomization, while maintaining a fixed z-axis offset.
    
    Args:
        env: The environment instance.
        env_ids: Target environment IDs.
        target_entity_cfg: Configuration for the target object (e.g., lid).
        reference_entity_cfg: Configuration for the reference object (e.g., pan).
        position_offset: [dx, dy, dz] offset to apply (default [0, 0, 0.1]).
    """
    env_ids = env_ids if env_ids is not None else torch.arange(env.num_envs, device=env.device)
    
    if position_offset is None:
        position_offset = [0.0, 0.0, 0.1]
    
    # Convert entity configs if needed
    if isinstance(target_entity_cfg, dict):
        target_entity_cfg = SceneEntityCfg(**target_entity_cfg)
    if isinstance(reference_entity_cfg, dict):
        reference_entity_cfg = SceneEntityCfg(**reference_entity_cfg)
    
    # Get the objects
    target_obj = env.sim.get_asset(target_entity_cfg.uid)
    reference_obj = env.sim.get_asset(reference_entity_cfg.uid)
    
    if target_obj is None:
        logger.log_error(f"Target object '{target_entity_cfg.uid}' not found.")
        return
    if reference_obj is None:
        logger.log_error(f"Reference object '{reference_entity_cfg.uid}' not found.")
        return
    
    if not isinstance(target_obj, (RigidObject, Articulation)):
        logger.log_warning(f"Target object '{target_entity_cfg.uid}' is not RigidObject or Articulation.")
        return
    if not isinstance(reference_obj, (RigidObject, Articulation)):
        logger.log_warning(f"Reference object '{reference_entity_cfg.uid}' is not RigidObject or Articulation.")
        return
    
    # Get reference object's pose
    ref_pose = reference_obj.get_local_pose()[env_ids, :]  # [num_env, 7] - [x,y,z, qw,qx,qy,qz]
    
    # Get target object's current pose
    tgt_pose = target_obj.get_local_pose()[env_ids, :].clone()  # [num_env, 7]
    
    # Sync x,y from reference, maintain z offset, keep rotation
    tgt_pose[:, 0] = ref_pose[:, 0] + position_offset[0]  # x
    tgt_pose[:, 1] = ref_pose[:, 1] + position_offset[1]  # y
    tgt_pose[:, 2] = ref_pose[:, 2] + position_offset[2]  # z (with offset)
    # Keep quaternion unchanged (tgt_pose[:, 3:7] stays the same)
    
    # Set the synchronized pose
    target_obj.set_local_pose(tgt_pose, env_ids=env_ids)
    target_obj.clear_dynamics(env_ids=env_ids)
#######Variable-count distractors (coverage collection)#######################
class place_distractors_from_library(replace_distractor_slots_from_library):
    """Place a variable number of library distractors on the table each reset.

    Pool preloading is inherited (all library assets are created once and parked below
    the floor, using the first slot as the template config). On each call ``count`` assets
    are placed inside ``region`` with uniform yaw, keeping clear of ``keepout_points``
    ([x, y, r]) and ``keepout_segments`` ([x1, y1, x2, y2, r]) and of each other. Each asset
    rests on ``table_z`` using the bottom of its mesh bounding box, so any origin works.
    Assets are drawn so that usage stays balanced across the library (least used first,
    ties random). ``count`` may be an int or a [low, high] range. The realised placement is
    stored in ``self.last_placement`` for logging.

    Library filters (init params): ``exclude_categories`` drops index categories and
    ``exclude_items`` drops single items by key (mesh file name without extension), e.g. the
    look-alikes of the task objects; ``pool_size`` preloads only a seeded random subset
    (``pool_seed``) so that a large library does not slow down start-up.
    glb/gltf files are y-up (glTF convention, DexSim turns them z-up on load), so their
    footprint and bottom height are computed after the same y-up -> z-up rotation.
    """

    def _load_asset_paths(self, params: Dict) -> list[str]:
        index_path = params.get("library_index_path", None)
        if index_path is not None and not os.path.isfile(self._resolve_local_or_data_path(index_path)):
            raise FileNotFoundError(
                f"Distractor library not found: {self._resolve_local_or_data_path(index_path)} "
                f"(library_index_path={index_path!r}, relative to the working directory). "
                "Install it from the repository root with `bash setup.sh distractors`.")
        paths = super()._load_asset_paths(params)
        self._kind_of = {}
        index_path = params.get("library_index_path", None)
        if index_path is not None:
            index_path = self._resolve_local_or_data_path(index_path)
            with open(index_path, "r", encoding="utf-8") as f:
                cats = json.load(f).get("categories", {})
            root = os.path.dirname(index_path)
            self._kind_of = {os.path.join(root, p): k for k, v in cats.items() for p in v}
        # per-asset collision overrides, e.g. {"meshes/x.glb": {"sdf_resolution": 256}}: items that only rest
        # still with an exact (SDF) or decomposed collision shape
        self._coll_of = {}
        if index_path is not None:
            with open(index_path, "r", encoding="utf-8") as f:
                coll = json.load(f).get("collision", {})
            self._coll_of = {os.path.join(root, p): c for p, c in coll.items()}
        exclude = set(params.get("exclude_categories", None) or [])
        if exclude:
            paths = [p for p in paths if self._kind_of.get(p) not in exclude]
        exclude_items = set(params.get("exclude_items", None) or [])
        if exclude_items:
            paths = [p for p in paths if os.path.splitext(os.path.basename(p))[0] not in exclude_items]
        pool_size = params.get("pool_size", None)
        if pool_size is not None and len(paths) > int(pool_size):
            paths = sorted(random.Random(params.get("pool_seed", 0)).sample(paths, int(pool_size)))
        return paths

    def _preload_asset_pool(self, env: EmbodiedEnv, params: Dict) -> None:
        """Same as the parent, plus the per-asset collision overrides from the library index."""
        template_uid = self._slot_uids[0] if len(self._slot_uids) > 0 else None
        if template_uid is None:
            logger.log_error("At least one distractor slot is required as template.")
        template_asset = env.sim.get_asset(template_uid)
        if template_asset is None or not isinstance(template_asset, RigidObject):
            logger.log_error(f"Template distractor slot '{template_uid}' must be a RigidObject.")
        template_cfg = deepcopy(template_asset.cfg)
        coll_of = getattr(self, "_coll_of", {})
        for idx, asset_path in enumerate(self._asset_paths):
            base_name = os.path.splitext(os.path.basename(asset_path))[0]
            pool_uid = f"distractor_pool_{idx:03d}_{base_name}"
            if env.sim.get_asset(pool_uid) is not None:
                logger.log_error(f"Duplicated distractor pool uid generated: {pool_uid}")
            pool_cfg = deepcopy(template_cfg)
            pool_cfg.uid = pool_uid
            pool_cfg.shape.fpath = asset_path
            for key, val in coll_of.get(asset_path, {}).items():
                setattr(pool_cfg.shape, key, val)
            pool_cfg.init_pos = self._compute_hidden_position(idx)
            pool_cfg.init_rot = (0.0, 0.0, 0.0)
            pool_obj = env.sim.add_rigid_object(cfg=pool_cfg)
            pool_obj.set_visible(not self._toggle_visibility_on_reset)
            self._pool_uids.append(pool_uid)

    def __init__(self, cfg: FunctorCfg, env: EmbodiedEnv):
        super().__init__(cfg, env)
        import trimesh

        scale = 1.0
        template = env.sim.get_asset(self._slot_uids[0]) if self._slot_uids else None
        if template is not None and getattr(template.cfg, "body_scale", None) is not None:
            scale = float(np.mean(template.cfg.body_scale))
        self._footprint = {}
        for uid, path in zip(self._pool_uids, self._asset_paths):
            mesh = trimesh.load(path, force="mesh", process=False)
            if path.lower().endswith((".glb", ".gltf")):
                v = mesh.vertices
                mesh = trimesh.Trimesh(np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1), mesh.faces, process=False)
            lo, hi = mesh.bounds * scale
            r = 0.5 * float(np.hypot(*(hi[:2] - lo[:2])))
            # radius about the origin, since yaw rotates about the origin
            r = max(r, float(np.max(np.linalg.norm(mesh.vertices[:, :2] * scale, axis=1))))
            self._footprint[uid] = {"r": r, "zmin": float(lo[2]), "h": float(hi[2] - lo[2]),
                                    "name": os.path.basename(path), "kind": self._kind_of.get(path, "")}
        self._usage = {uid: 0 for uid in self._pool_uids}
        self.last_placement: list[dict] = []

    def __call__(
        self,
        env: EmbodiedEnv,
        env_ids: torch.Tensor | None,
        entity_cfgs: List[SceneEntityCfg],
        count=0,
        region: List[List[float]] | None = None,
        keepout_points: List[List[float]] | None = None,
        keepout_segments: List[List[float]] | None = None,
        table_z: float = 0.825,
        min_gap: float = 0.02,
        z_rotation_range: Tuple[float, float] = (-180.0, 180.0),
        max_tries: int = 300,
        physics_update_step: int = 1,
        visible_cameras: List[Dict] | None = None,
        protect_points: List[List[float]] | None = None,
        settle_steps: int = 20,
        settle_max_rot_deg: float = 1.0,
        settle_max_move: float = 0.002,
        settle_retries: int = 3,
        height_limits: List[Dict] | None = None,
        near_points: List[List[float]] | None = None,
        near_segments: List[List[float]] | None = None,
        **unused,
    ) -> None:
        """``visible_cameras``: look_at cameras ({eye, target, up, intr=[fx, fy, cx, cy], width, height, margin,
        require_visible}). A distractor's image box must not contain any of ``protect_points`` (world xyz, e.g.
        task keypoints); with ``require_visible`` (default True) its bounding cylinder must also be inside the image
        with the margin. Distractors may be partly or fully outside the image when require_visible is False.

        Settle check: after placing, physics runs ``settle_steps`` steps; any distractor that turned more than
        ``settle_max_rot_deg`` or slid more than ``settle_max_move`` (m) from its placed pose (e.g. it was put under a
        robot arm and got pushed) is taken away and placed again elsewhere, up to ``settle_retries`` times; items
        that still move are removed. ``settle_steps=0`` disables the check.

        ``near_points`` ([x, y, r]) / ``near_segments`` ([x1, y1, x2, y2, r]): when given, a distractor must come within
        r of at least one of them (its footprint edge, i.e. centre distance < r + footprint radius), so that it sits
        next to the task objects as in the real demos.

        ``height_limits``: list of {"region": [[x_min, y_min], [x_max, y_max]], "max_h": m}. A distractor taller than
        ``max_h`` may not overlap the region (e.g. the table area under the robot arms, where tall items get pushed
        by the arm links at reset)."""
        cams = []
        for c in visible_cameras or []:
            eye, tgt, up = (np.asarray(c[k], dtype=float) for k in ("eye", "target", "up"))
            f = tgt - eye
            f /= np.linalg.norm(f)
            rr = np.cross(f, up)
            rr /= np.linalg.norm(rr)
            cams.append((eye, f, rr, np.cross(rr, f), c["intr"], c["width"], c["height"], c.get("margin", 10),
                         bool(c.get("require_visible", True))))

        def project(cam, pts):
            eye, f, rr, uu, (fx, fy, cx, cy) = cam[:5]
            d = np.asarray(pts, dtype=float) - eye
            zc = d @ f
            if np.any(zc <= 1e-6):
                return None
            return np.stack([fx * (d @ rr) / zc + cx, -fy * (d @ uu) / zc + cy], axis=1)

        protect_uv = [project(c, protect_points) if protect_points else None for c in cams]
        ring = np.stack([np.cos(np.linspace(0, 2 * np.pi, 8, endpoint=False)),
                         np.sin(np.linspace(0, 2 * np.pi, 8, endpoint=False))], axis=1)

        def camera_ok(x, y, fp):
            if not cams:
                return True
            xy = np.array([x, y]) + fp["r"] * ring
            pts = np.concatenate([np.c_[xy, np.full(8, table_z)], np.c_[xy, np.full(8, table_z + fp["h"])]])
            for cam, puv in zip(cams, protect_uv):
                uv = project(cam, pts)
                w, h, m, need = cam[5], cam[6], cam[7], cam[8]
                if uv is None:
                    if need:
                        return False
                    continue  # behind the camera: cannot cover anything
                if need and (uv[:, 0].min() < m or uv[:, 1].min() < m or uv[:, 0].max() > w - m or uv[:, 1].max() > h - m):
                    return False
                if puv is not None:
                    lo, hi = uv.min(0) - 3, uv.max(0) + 3
                    if np.any(np.all((puv > lo) & (puv < hi), axis=1)):
                        return False
            return True

        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        self._hide_scene_objects(env, self._pool_uids, env_ids=env_ids, update_visibility=self._toggle_visibility_on_reset)
        self._hide_scene_objects(env, self._slot_uids, env_ids=env_ids, update_visibility=self._toggle_visibility_on_reset)
        if isinstance(count, (list, tuple)):
            count = random.randint(int(count[0]), int(count[1]))
        count = max(0, min(int(count), len(self._pool_uids)))
        region = region or [[0.35, -0.45], [0.80, 0.45]]
        keepout_points = keepout_points or []
        keepout_segments = keepout_segments or []

        def seg_dist(x, y, s):
            a, b, p = np.array(s[:2]), np.array(s[2:4]), np.array([x, y])
            ab = b - a
            t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
            return float(np.linalg.norm(a + t * ab - p))

        def too_tall(x, y, fp):
            for lim in height_limits or []:
                (x0, y0), (x1, y1) = lim["region"]
                dx, dy = max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1)
                if fp["h"] > lim["max_h"] and dx * dx + dy * dy < fp["r"] ** 2:
                    return True
            return False

        def sample_spot(uid, others, avoid):
            fp = self._footprint[uid]
            limited = bool(height_limits) and any(fp["h"] > lim["max_h"] for lim in height_limits)
            for _ in range(max_tries):
                x = random.uniform(region[0][0], region[1][0])
                y = random.uniform(region[0][1], region[1][1])
                if any(np.hypot(x - p[0], y - p[1]) < p[2] + fp["r"] for p in keepout_points + avoid):
                    continue
                if any(seg_dist(x, y, s) < s[4] + fp["r"] for s in keepout_segments):
                    continue
                if any(np.hypot(x - q["x"], y - q["y"]) < q["r"] + fp["r"] + min_gap for q in others):
                    continue
                if (near_points or near_segments) and not (
                        any(np.hypot(x - p[0], y - p[1]) < p[2] + fp["r"] for p in near_points or [])
                        or any(seg_dist(x, y, q) < q[4] + fp["r"] for q in near_segments or [])):
                    continue
                if limited and too_tall(x, y, fp):
                    continue
                if not camera_ok(x, y, fp):
                    continue
                yaw = random.uniform(*z_rotation_range)
                return {"uid": uid, "name": fp["name"], "kind": fp["kind"], "x": x, "y": y, "yaw": yaw, "r": fp["r"]}
            return None

        def put(item):
            obj = env.sim.get_rigid_object(item["uid"])
            pose = torch.zeros((len(env_ids), 7), device=env.device)
            pose[:, 0], pose[:, 1] = item["x"], item["y"]
            pose[:, 2] = table_z - self._footprint[item["uid"]]["zmin"] + 0.001  # 1 mm above the table (as RoboTwin)
            half = np.radians(item["yaw"]) * 0.5
            pose[:, 3], pose[:, 6] = float(np.cos(half)), float(np.sin(half))
            if self._toggle_visibility_on_reset:
                obj.set_visible(True)
            obj.set_local_pose(pose, env_ids=env_ids)
            self._set_collision_enabled(obj, env, env_ids, True)
            obj.clear_dynamics(env_ids=env_ids)

        def moved(item):
            M = env.sim.get_rigid_object(item["uid"]).get_local_pose(to_matrix=True)[env_ids].float().cpu().numpy()
            c, s_ = np.cos(np.radians(item["yaw"])), np.sin(np.radians(item["yaw"]))
            Rt = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
            for m in M:
                ang = np.degrees(np.arccos(np.clip((np.trace(Rt.T @ m[:3, :3]) - 1) / 2, -1, 1)))
                if ang > settle_max_rot_deg or np.hypot(m[0, 3] - item["x"], m[1, 3] - item["y"]) > settle_max_move:
                    return True
            return False

        order = sorted(self._pool_uids, key=lambda u: (self._usage[u], random.random()))
        placed: list[dict] = []
        for uid in order:
            if len(placed) >= count:
                break
            item = sample_spot(uid, placed, [])
            if item is not None:
                placed.append(item)
        for item in placed:
            put(item)
        if physics_update_step > 0:
            env.sim.update(step=physics_update_step)
        self.last_settle_retries = 0
        self.last_settle_removed = []
        self.last_settle_moved = []
        if settle_steps > 0 and placed:
            failed_spots: dict = {}
            for attempt in range(settle_retries + 1):
                env.sim.update(step=settle_steps)
                bad = [it for it in placed if moved(it)]
                if not bad:
                    break
                self.last_settle_moved += [{"name": it["name"], "x": it["x"], "y": it["y"],
                                            "h": self._footprint[it["uid"]]["h"]} for it in bad]
                for it in bad:
                    placed.remove(it)
                    self._hide_scene_objects(env, [it["uid"]], env_ids=env_ids,
                                             update_visibility=self._toggle_visibility_on_reset)
                    failed_spots.setdefault(it["uid"], []).append([it["x"], it["y"], it["r"]])
                if attempt == settle_retries:
                    self.last_settle_removed = [it["name"] for it in bad]
                    break
                self.last_settle_retries += 1
                for it in bad:
                    again = sample_spot(it["uid"], placed, failed_spots[it["uid"]])
                    if again is None:
                        self.last_settle_removed.append(it["name"])
                        continue
                    put(again)
                    placed.append(again)
                env.sim.update(step=max(1, physics_update_step))
        for item in placed:
            self._usage[item["uid"]] += 1
        self.last_placement = [{k: v for k, v in it.items()} for it in placed]
        self.last_placement_requested = count
#######Variable-count distractors (coverage collection)#######################################################################################################################################################################
#######Task-aware distractors (all tasks)#######################
class place_distractors_for_task(place_distractors_from_library):
    """Library distractors placed next to the task objects, clear of the expert's motion.

    Same library, pool, settle check, height limits and camera checks as
    ``place_distractors_from_library``; the placement rules come from the task objects
    (``task_uids``) read from the scene at reset instead of hand-written keep-out shapes:

    * every task object is reduced to the convex hull of its mesh on the table plane;
    * a distractor keeps ``clear_obj`` (m, edge to edge) from every task object
      (``clear_by_uid`` overrides per object); with ``near_max`` it must also come within that of at least one;
    * it is sampled in ``region`` (default: the whole table, as RoboTwin 2.0; with ``footprint_inside_region`` its
      whole footprint stays inside); with ``region_margin`` ([front/back, left/right]) the region shrinks to the box
      around the task objects widened by that margin;
    * in the top camera its image box must not cover the task objects (their top outline).

    After the expert has planned (``after_plan``, called by the data-generation script before
    execution), the planned joint path is replayed with forward kinematics: the arm links and
    every task object that a closing gripper picks up (carried rigidly until the gripper opens)
    sweep a set of points. A distractor of height h must keep ``clear_path`` (m, edge distance)
    from every swept point lower than its top + ``path_z_margin``; distractors that do not are
    placed again under all rules, or removed. Without a plan (e.g. policy evaluation) only the
    reset rules apply.

    ``table_uid``: the table rigid object; ``table_z`` follows its height change from the
    configured pose (tasks that randomise the table height).
    """

    def __init__(self, cfg: FunctorCfg, env: EmbodiedEnv):
        super().__init__(cfg, env)
        p = cfg.params
        self._env = env
        self._task_uids = list(p.get("task_uids", []))
        self._attach_whole = set(p.get("attach_whole", []))
        self._local_cache: dict = {}
        self._hull_cache: dict = {}
        self._robot_local = None
        self._rng = np.random.default_rng(0)
        self._ctx = None
        self.last_relocated: list = []
        self.last_removed_after_plan: list = []
        hooks = getattr(env, "after_demo_plan_hooks", None)
        if hooks is None:
            hooks = []
            env.after_demo_plan_hooks = hooks
        hooks.append(self.after_plan)
        self._log_path = os.environ.get("DISTRACTOR_LOG", "")
        # distractor poses after the plan-time placement, compared with the poses during and at the end of the
        # episode (env.reset checks task success before it resets the objects). With ``fail_if_moved``
        # ({"xy": m, "dz": m, "tilt_deg": deg}) an episode in which a distractor was pushed further than that
        # does not count as a success, so the data-generation script does not save it. Only episodes with an
        # expert plan are checked (policy evaluation is not affected).
        self._fail_cfg = p.get("fail_if_moved", None)
        self._ref: dict | None = None
        self.last_moved: dict | None = None
        self._pushed = False
        orig_success = env.is_task_success

        def is_task_success(*a, **k):
            ok = orig_success(*a, **k)
            self._measure_moved(ok)
            return self._veto(ok)

        env.is_task_success = is_task_success
        orig_state = getattr(env, "compute_task_state", None)
        if orig_state is not None:

            def compute_task_state(*a, **k):
                out = orig_state(*a, **k)
                if not (isinstance(out, tuple) and len(out) >= 1 and torch.is_tensor(out[0])):
                    return out
                self._measure_moved(None)
                return (self._veto(out[0]),) + tuple(out[1:])

            env.compute_task_state = compute_task_state

    # ------------------------------------------------------------------ geometry
    def _surface(self, v: np.ndarray, spacing: float, cap: int) -> np.ndarray:
        """Points spread evenly (about one per spacing^2) over the convex hull surface of v, plus the hull corners.
        Mesh vertices alone leave long gaps on thin or long parts (a test tube, a pipette tip, a forearm)."""
        v = np.asarray(v, dtype=np.float64).reshape(-1, 3)
        try:
            from scipy.spatial import ConvexHull

            h = ConvexHull(v, qhull_options="QJ")
        except Exception:  # flat or tiny part
            return self._sub(v, cap)
        tri = v[h.simplices]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        n = int(np.clip(area.sum() / spacing**2, 16, cap))
        k = self._rng.choice(len(tri), n, p=area / area.sum())
        a, b = self._rng.random(n), self._rng.random(n)
        flip = a + b > 1
        a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
        pts = tri[k, 0] + a[:, None] * (tri[k, 1] - tri[k, 0]) + b[:, None] * (tri[k, 2] - tri[k, 0])
        return np.concatenate([v[np.unique(h.vertices)], pts])

    def _sub(self, pts: np.ndarray, n: int) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        if len(pts) > n:
            pts = pts[self._rng.choice(len(pts), n, replace=False)]
        return pts

    def _local_points(self, asset, uid: str, link: str | None) -> np.ndarray | None:
        key = (uid, link)
        if key not in self._local_cache:
            if link is None:
                v = asset.get_vertices(scale=True)[0].cpu().numpy()
            else:
                v = np.asarray(asset.body_data.link_vert_face[link][0])
                if torch.is_tensor(v):
                    v = v.cpu().numpy()
            self._local_cache[key] = self._surface(v, 0.01, 800) if len(v) else None
        return self._local_cache[key]

    def _task_parts(self, env, eid: int = 0) -> list[dict]:
        """Task object parts: {uid, link, loc (N,3) local points, M (4,4) world pose}."""
        parts = []
        for uid in self._task_uids:
            a = env.sim.get_asset(uid)
            if isinstance(a, RigidObject):
                loc = self._local_points(a, uid, None)
                if loc is not None:
                    M = a.get_local_pose(to_matrix=True)[eid].float().cpu().numpy()
                    parts.append({"uid": uid, "link": None, "loc": loc, "M": M})
            elif isinstance(a, Articulation):
                for ln in a.link_names:
                    loc = self._local_points(a, uid, ln)
                    if loc is None:
                        continue
                    M = a.get_link_pose(ln, to_matrix=True)[eid].float().cpu().numpy()
                    parts.append({"uid": uid, "link": ln, "loc": loc, "M": M})
            else:
                logger.log_warning(f"place_distractors_for_task: task object '{uid}' not found.")
        return parts

    @staticmethod
    def _world(part: dict, M: np.ndarray | None = None) -> np.ndarray:
        M = part["M"] if M is None else M
        return part["loc"] @ M[:3, :3].T + M[:3, 3]

    @staticmethod
    def _hull(xy: np.ndarray) -> np.ndarray:
        """Convex hull (counter-clockwise) of 2D points (monotone chain)."""
        pts = sorted(set(map(tuple, np.round(xy, 5))))
        if len(pts) < 3:
            return np.asarray(pts, dtype=float)

        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        lo, up = [], []
        for q in pts:
            while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
                lo.pop()
            lo.append(q)
        for q in reversed(pts):
            while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0:
                up.pop()
            up.append(q)
        return np.asarray(lo[:-1] + up[:-1], dtype=float)

    @staticmethod
    def _poly_dist(x: float, y: float, poly: np.ndarray) -> float:
        """Distance from (x, y) to a convex polygon (0 inside)."""
        if len(poly) == 1:
            return float(np.hypot(x - poly[0, 0], y - poly[0, 1]))
        p = np.array([x, y])
        a, b = poly, np.roll(poly, -1, axis=0)
        ab = b - a
        t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0.0, 1.0)
        d = np.linalg.norm(a + t[:, None] * ab - p, axis=1).min()
        if len(poly) >= 3 and np.all(ab[:, 0] * (p[1] - a[:, 1]) - ab[:, 1] * (p[0] - a[:, 0]) >= 0):
            return 0.0
        return float(d)

    # ------------------------------------------------------------------ swept volume
    def _robot_parts(self, robot) -> list:
        if self._robot_local is None:
            out = []
            for ln in robot.link_names:
                if not ln.startswith(("left_", "right_")) or "base" in ln and "gripper" not in ln:
                    continue
                v = np.asarray(robot.body_data.link_vert_face[ln][0])
                if len(v):
                    out.append((ln, self._surface(v, 0.015, 400)))
            self._robot_local = out
        return self._robot_local

    def _hull_dist(self, part: dict, M: np.ndarray, p: np.ndarray) -> tuple:
        """(distance from world point p to the part's convex hull at pose M, hull volume)."""
        key = (part["uid"], part["link"])
        if key not in self._hull_cache:
            from scipy.spatial import ConvexHull

            try:
                h = ConvexHull(part["loc"], qhull_options="QJ")
                self._hull_cache[key] = (h.equations, float(h.volume))
            except Exception:  # degenerate (flat) part: fall back to its points
                self._hull_cache[key] = (None, 0.0)
        eq, vol = self._hull_cache[key]
        if eq is None:
            return float(np.linalg.norm(self._world(part, M) - p, axis=1).min()), vol
        xl = M[:3, :3].T @ (np.asarray(p, dtype=np.float64) - M[:3, 3])
        return max(0.0, float((eq[:, :3] @ xl + eq[:, 3]).max())), vol

    @staticmethod
    def _closed(g: np.ndarray) -> np.ndarray:
        """Gripper closed flags from its commands: a drop of 30 % of the commanded range closes it, a rise of 30 %
        opens it (some grasps only half-close, e.g. a test tube). A closed stretch starts where the command first
        comes within 15 % of the range of its lowest value in that stretch, so narrowing to a pre-grasp opening on the
        way to the object (e.g. 1.0 -> 0.6, then 0.0 at the grasp) is not taken as the grasp."""
        rng = float(g.max() - g.min())
        out = np.zeros(len(g), dtype=bool)
        if rng < 1e-6:
            return out
        st = g[0] < g.min() + 0.5 * rng
        ext = g[0]
        for i, v in enumerate(g):
            if not st:
                ext = max(ext, v)
                if v < ext - 0.3 * rng:
                    st, ext = True, v
            else:
                ext = min(ext, v)
                if v > ext + 0.3 * rng:
                    st, ext = False, v
            out[i] = st
        i = 0
        while i < len(g):
            if not out[i]:
                i += 1
                continue
            j = i
            while j < len(g) and out[j]:
                j += 1
            k = i + int(np.argmax(g[i:j] <= g[i:j].min() + 0.15 * rng))
            out[i:k] = False
            i = j
        return out

    def _plan_sweep(self, env, action_list) -> np.ndarray:
        """World points swept by the arm links and by the task objects the grippers carry."""
        robot = env.robot
        A = action_list.float().cpu().numpy() if torch.is_tensor(action_list) else np.stack(
            [np.asarray(a.cpu() if torch.is_tensor(a) else a, dtype=np.float32) for a in action_list])
        A = A.reshape(len(A), -1)
        ids = list(env.active_joint_ids)
        names = list(robot.joint_names)
        q0 = robot.get_qpos()[0].float().cpu().numpy()
        Q = np.repeat(q0[None], len(A), axis=0)
        Q[:, ids] = A[:, : len(ids)]
        grip = {}
        for side in ("left", "right"):
            j7, j8 = names.index(f"{side}_joint7"), names.index(f"{side}_joint8")
            g = Q[:, j7].copy()
            grip[side] = g
            scale = 0.05 if g.max() > 0.2 else 1.0  # normalised gripper commands (0-1) -> metres
            Q[:, j7] = g * scale
            Q[:, j8] = g * scale
        step = max(1, len(Q) // 300)
        T = np.arange(0, len(Q), step)
        if T[-1] != len(Q) - 1:
            T = np.append(T, len(Q) - 1)
        chain = robot.pk_chain
        jn = chain.get_joint_parameter_names()
        th = torch.as_tensor(Q[T][:, [names.index(n) for n in jn]], dtype=torch.float32, device=robot.device)
        fk = Articulation.compute_fk(robot, th, to_dict=True)
        root = robot.get_local_pose(to_matrix=True)[0].float().cpu().numpy()
        # correct the chain root to the simulated link pose (same qpos at reset)
        th0 = torch.as_tensor(q0[[names.index(n) for n in jn]][None], dtype=torch.float32, device=robot.device)
        fk0 = Articulation.compute_fk(robot, th0, to_dict=True)
        L6 = {}
        pts = []
        for ln, loc in self._robot_parts(robot):
            if ln not in fk:
                continue
            Ms = fk[ln].get_matrix().cpu().numpy()
            sim = robot.get_link_pose(ln, to_matrix=True)[0].float().cpu().numpy()
            corr = sim @ np.linalg.inv(fk0[ln].get_matrix()[0].cpu().numpy())
            Ms = corr[None] @ Ms
            pts.append((loc[None] @ Ms[:, :3, :3].transpose(0, 2, 1) + Ms[:, None, :3, 3]).reshape(-1, 3))
            if ln.endswith("link6"):
                L6[ln.split("_")[0]] = Ms
        # carried task objects
        parts = self._task_parts(env)
        state = {i: pr["M"].copy() for i, pr in enumerate(parts)}
        held = {"left": None, "right": None}
        closed = {s: self._closed(grip[s]) for s in grip}
        moving = set()
        obj_pts = []
        for k, t in enumerate(T):
            for side in ("left", "right"):
                if side not in L6:
                    continue
                M6 = L6[side][k]
                was = closed[side][T[k - 1]] if k > 0 else closed[side][0]
                now = closed[side][t]
                if now and not was and held[side] is None and grip[side].max() - grip[side].min() > 1e-6:
                    tcp = M6[:3, 3] + 0.13 * M6[:3, 2]
                    # nearest part by distance to its convex hull (thin parts such as a test tube have mesh vertices
                    # only at their ends); ties inside several hulls go to the smallest part
                    best, bk = None, (0.05, np.inf)
                    for i, pr in enumerate(parts):
                        hk = self._hull_dist(pr, state[i], tcp)
                        if hk < bk:
                            best, bk = i, hk
                    if best is not None:
                        pr = parts[best]
                        group = [i for i, q in enumerate(parts) if q["uid"] == pr["uid"]] \
                            if (pr["link"] is None or pr["uid"] in self._attach_whole) else [best]
                        held[side] = {i: np.linalg.inv(M6) @ state[i] for i in group}
                elif not now and held[side] is not None:
                    held[side] = None
                if held[side] is not None:
                    for i, rel in held[side].items():
                        state[i] = M6 @ rel
                        moving.add(i)
            for i in moving:
                obj_pts.append(self._world(parts[i], state[i]))
        pts += obj_pts
        self.last_carried = sorted({parts[i]["uid"] + ("/" + parts[i]["link"] if parts[i]["link"] else "") for i in moving})
        return np.concatenate(pts) if pts else np.zeros((0, 3))

    # ------------------------------------------------------------------ placement
    def _build_ctx(self, env, env_ids, P: dict) -> dict:
        table_z = float(P.get("table_z", 0.825))
        tuid = P.get("table_uid", None)
        if tuid is not None:
            tb = env.sim.get_rigid_object(tuid)
            if tb is not None:
                table_z += float(tb.get_local_pose()[0, 2]) - float(tb.cfg.init_pos[2])
        parts = self._task_parts(env)
        objs = {}
        for pr in parts:
            w = self._world(pr)
            objs.setdefault(pr["uid"], []).append(w)
        hulls, tops = {}, {}
        for uid, ws in objs.items():
            w = np.concatenate(ws)
            hulls[uid] = self._hull(w[:, :2])
            tops[uid] = float(w[:, 2].max())
        allxy = np.concatenate([h for h in hulls.values()]) if hulls else np.zeros((1, 2))
        g = P.get("region", [[0.30, -0.45], [0.85, 0.45]])
        if P.get("region_margin", None) is None:  # whole region (e.g. the whole table, as RoboTwin 2.0)
            region = [list(g[0]), list(g[1])]
        else:
            mx, my = P["region_margin"]
            region = [[max(g[0][0], allxy[:, 0].min() - mx), max(g[0][1], allxy[:, 1].min() - my)],
                      [min(g[1][0], allxy[:, 0].max() + mx), min(g[1][1], allxy[:, 1].max() + my)]]
        protect = []
        for uid, h in hulls.items():
            sel = h[np.linspace(0, len(h) - 1, min(len(h), 8)).astype(int)]
            protect += [[x, y, tops[uid]] for x, y in sel]
            protect.append([*h.mean(0), tops[uid]])
        return {"table_z": table_z, "hulls": hulls, "region": region, "protect": protect,
                "clear": float(P.get("clear_obj", 0.03)), "clear_by": dict(P.get("clear_by_uid", {}) or {}),
                "near": P.get("near_max", None), "inside": bool(P.get("footprint_inside_region", False)),
                "kd": None, "sweep_z": None}

    def _sampler(self, env, env_ids, P: dict, ctx: dict):
        cams = []
        for c in P.get("visible_cameras", None) or []:
            eye, tgt, up = (np.asarray(c[k], dtype=float) for k in ("eye", "target", "up"))
            f = tgt - eye
            f /= np.linalg.norm(f)
            rr = np.cross(f, up)
            rr /= np.linalg.norm(rr)
            cams.append((eye, f, rr, np.cross(rr, f), c["intr"], c.get("margin", 8)))

        def project(cam, pts):
            eye, f, rr, uu, (fx, fy, cx, cy) = cam[:5]
            d = np.asarray(pts, dtype=float) - eye
            zc = d @ f
            if np.any(zc <= 1e-6):
                return None
            return np.stack([fx * (d @ rr) / zc + cx, -fy * (d @ uu) / zc + cy], axis=1)

        protect_uv = [project(c, ctx["protect"]) if ctx["protect"] else None for c in cams]
        ring = np.stack([np.cos(np.linspace(0, 2 * np.pi, 8, endpoint=False)),
                         np.sin(np.linspace(0, 2 * np.pi, 8, endpoint=False))], axis=1)
        tz = ctx["table_z"]
        height_limits = P.get("height_limits", None) or []
        min_gap = float(P.get("min_gap", 0.02))
        clear_path = float(P.get("clear_path", 0.07))
        path_z_margin = float(P.get("path_z_margin", 0.02))
        zr = P.get("z_rotation_range", (-180.0, 180.0))
        region = ctx["region"]

        def camera_ok(x, y, fp):
            if not cams:
                return True
            xy = np.array([x, y]) + fp["r"] * ring
            pts = np.concatenate([np.c_[xy, np.full(8, tz)], np.c_[xy, np.full(8, tz + fp["h"])]])
            for cam, puv in zip(cams, protect_uv):
                uv = project(cam, pts)
                if uv is None or puv is None:
                    continue
                lo, hi = uv.min(0) - cam[5], uv.max(0) + cam[5]
                if np.any(np.all((puv > lo) & (puv < hi), axis=1)):
                    return False
            return True

        def too_tall(x, y, fp):
            for lim in height_limits:
                (x0, y0), (x1, y1) = lim["region"]
                dx, dy = max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1)
                if fp["h"] > lim["max_h"] and dx * dx + dy * dy < fp["r"] ** 2:
                    return True
            return False

        def path_ok(x, y, fp):
            kd = ctx.get("kd")
            if kd is None:
                return True
            idx = kd.query_ball_point([x, y], fp["r"] + clear_path)
            return not idx or not np.any(ctx["sweep_z"][idx] < tz + fp["h"] + path_z_margin)

        def spot_ok(x, y, fp):
            d = {uid: self._poly_dist(x, y, h) for uid, h in ctx["hulls"].items()}
            if any(d[u] < fp["r"] + ctx["clear_by"].get(u, ctx["clear"]) for u in d):
                return False
            if ctx["near"] is not None and d and min(d.values()) > fp["r"] + ctx["near"]:
                return False
            return not too_tall(x, y, fp) and path_ok(x, y, fp) and camera_ok(x, y, fp)

        def sample_spot(uid, others, avoid, tries=300):
            fp = self._footprint[uid]
            pad = fp["r"] if ctx["inside"] else 0.0  # whole footprint on the table: nothing hangs over the edge
            if region[0][0] + pad >= region[1][0] - pad or region[0][1] + pad >= region[1][1] - pad:
                return None
            for _ in range(tries):
                x = random.uniform(region[0][0] + pad, region[1][0] - pad)
                y = random.uniform(region[0][1] + pad, region[1][1] - pad)
                if any(np.hypot(x - p[0], y - p[1]) < p[2] + fp["r"] for p in avoid):
                    continue
                if any(np.hypot(x - q["x"], y - q["y"]) < q["r"] + fp["r"] + min_gap for q in others):
                    continue
                if not spot_ok(x, y, fp):
                    continue
                return {"uid": uid, "name": fp["name"], "kind": fp["kind"], "x": x, "y": y,
                        "yaw": random.uniform(*zr), "r": fp["r"], "h": fp["h"]}
            return None

        def put(item):
            obj = env.sim.get_rigid_object(item["uid"])
            pose = torch.zeros((len(env_ids), 7), device=env.device)
            pose[:, 0], pose[:, 1] = item["x"], item["y"]
            pose[:, 2] = tz - self._footprint[item["uid"]]["zmin"] + 0.001
            item["z"] = float(pose[0, 2])
            half = np.radians(item["yaw"]) * 0.5
            pose[:, 3], pose[:, 6] = float(np.cos(half)), float(np.sin(half))
            if self._toggle_visibility_on_reset:
                obj.set_visible(True)
            obj.set_local_pose(pose, env_ids=env_ids)
            self._set_collision_enabled(obj, env, env_ids, True)
            obj.clear_dynamics(env_ids=env_ids)

        def hide(item):
            self._hide_scene_objects(env, [item["uid"]], env_ids=env_ids,
                                     update_visibility=self._toggle_visibility_on_reset)

        def moved(item):
            M = env.sim.get_rigid_object(item["uid"]).get_local_pose(to_matrix=True)[env_ids].float().cpu().numpy()
            c, s_ = np.cos(np.radians(item["yaw"])), np.sin(np.radians(item["yaw"]))
            Rt = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
            for m in M:
                ang = np.degrees(np.arccos(np.clip((np.trace(Rt.T @ m[:3, :3]) - 1) / 2, -1, 1)))
                if ang > P.get("settle_max_rot_deg", 1.0) or abs(m[2, 3] - item.get("z", m[2, 3])) > 0.01 or \
                        np.hypot(m[0, 3] - item["x"], m[1, 3] - item["y"]) > P.get("settle_max_move", 0.002):
                    return True
            return False

        return sample_spot, put, hide, moved, spot_ok

    def _settle(self, env, placed, fns, P, failed_spots):
        sample_spot, put, hide, moved, _ = fns
        steps, retries = int(P.get("settle_steps", 20)), int(P.get("settle_retries", 3))
        removed = []
        if steps <= 0 or not placed:
            return removed
        for attempt in range(retries + 1):
            env.sim.update(step=steps)
            bad = [it for it in placed if moved(it)]
            if not bad:
                break
            for it in bad:
                placed.remove(it)
                failed_spots.setdefault(it["uid"], []).append([it["x"], it["y"], it["r"]])
            if attempt == retries:
                for it in bad:
                    hide(it)
                removed += [it["name"] for it in bad]
                break
            # re-place without hiding first: hiding disables collision, and enabling it again within the same
            # physics frame does not take effect (the item would fall through the table)
            for it in bad:
                again = sample_spot(it["uid"], placed, failed_spots[it["uid"]])
                if again is None:
                    hide(it)
                    removed.append(it["name"])
                    continue
                put(again)
                placed.append(again)
            env.sim.update(step=1)
        return removed

    def __call__(self, env, env_ids, entity_cfgs, count=0, **params) -> None:
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        P = dict(params)
        if not P.get("balance_usage", True):
            # Evaluation: pick items by the episode seed alone. The usage counts carry over between episodes and
            # depend on earlier settle results, so the same seed would show different items after a different history.
            self._usage = {uid: 0 for uid in self._pool_uids}
        self._flush_moved()
        self._hide_scene_objects(env, self._pool_uids, env_ids=env_ids, update_visibility=self._toggle_visibility_on_reset)
        self._hide_scene_objects(env, self._slot_uids, env_ids=env_ids, update_visibility=self._toggle_visibility_on_reset)
        # let the hidden state (collision off) take effect before items are placed again; an item used in the previous
        # episode would otherwise keep collision off and fall through the table
        env.sim.update(step=1)
        if isinstance(count, dict):  # {"bins": [[lo, hi], ...], "weights": [...]}
            lo_hi = random.choices(count["bins"], weights=count["weights"])[0]
            count = random.randint(int(lo_hi[0]), int(lo_hi[1]))
        if isinstance(count, (list, tuple)):
            count = random.randint(int(count[0]), int(count[1]))
        count = max(0, min(int(count), len(self._pool_uids)))
        ctx = self._build_ctx(env, env_ids, P)
        fns = self._sampler(env, env_ids, P, ctx)
        self._ctx = (env_ids, P, ctx, fns)
        sample_spot, put = fns[0], fns[1]
        placed: list = []
        for uid in sorted(self._pool_uids, key=lambda u: (self._usage[u], random.random())):
            if len(placed) >= count:
                break
            item = sample_spot(uid, placed, [], tries=int(P.get("max_tries", 300)))
            if item is not None:
                placed.append(item)
        for item in placed:
            put(item)
        env.sim.update(step=max(1, int(P.get("physics_update_step", 1))))
        self.last_settle_removed = self._settle(env, placed, fns, P, {})
        for item in placed:
            self._usage[item["uid"]] += 1
        self.last_placement = placed
        self.last_placement_requested = count
        self.last_relocated, self.last_removed_after_plan, self.last_carried = [], [], []

    def _measure_moved(self, success) -> None:
        """Displacement of every placed distractor since the plan-time placement (env 0)."""
        if not self._ref:
            return
        out = {}
        for uid, (name, M0) in self._ref.items():
            M1 = self._env.sim.get_rigid_object(uid).get_local_pose(to_matrix=True)[0].float().cpu().numpy()
            c = np.clip((np.trace(M0[:3, :3].T @ M1[:3, :3]) - 1) / 2, -1.0, 1.0)
            t = np.clip(float(M0[:3, 2] @ M1[:3, 2]), -1.0, 1.0)
            out[name] = {"xy": float(np.hypot(*(M1[:2, 3] - M0[:2, 3]))), "dz": float(M1[2, 3] - M0[2, 3]),
                         "rot_deg": float(np.degrees(np.arccos(c))), "tilt_deg": float(np.degrees(np.arccos(t)))}
        cfg = self._fail_cfg
        if cfg and not self._pushed:
            self._pushed = any(v["xy"] > cfg.get("xy", np.inf) or abs(v["dz"]) > cfg.get("dz", np.inf)
                               or v["tilt_deg"] > cfg.get("tilt_deg", np.inf) for v in out.values())
            if self._pushed:
                logger.log_warning("place_distractors_for_task: a distractor was pushed; the episode does not count "
                                   "as a success.")
        if success is None and self.last_moved is not None:
            success = self.last_moved["success"]
        elif success is not None:
            try:
                success = bool(torch.as_tensor(success).reshape(-1)[0].item())
            except Exception:
                success = None
        self.last_moved = {"success": success, "items": out}

    def _veto(self, success):
        """success with env 0 set to False when a distractor was pushed (fail_if_moved)."""
        if not self._pushed or not torch.is_tensor(success):
            return success
        success = success.clone()
        success.reshape(-1)[0] = False
        return success

    def _flush_moved(self) -> None:
        """Write the previous episode's displacement record (once per planned episode)."""
        if self._ref is not None and self.last_moved is not None and self._log_path:
            items = self.last_moved["items"]
            rec = {"episode_end": True, "success": self.last_moved["success"], "pushed": self._pushed,
                   "max_xy": round(max([v["xy"] for v in items.values()], default=0.0), 4),
                   "max_rot_deg": round(max([v["rot_deg"] for v in items.values()], default=0.0), 2),
                   "max_tilt_deg": round(max([v["tilt_deg"] for v in items.values()], default=0.0), 2),
                   "moved": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in items.items()
                             if v["xy"] > 0.005 or v["rot_deg"] > 5.0 or abs(v["dz"]) > 0.01}}
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        self._ref, self.last_moved, self._pushed = None, None, False

    def after_plan(self, action_list) -> None:
        """Move distractors that are in the way of the planned motion (called before execution)."""
        if self._ctx is None or action_list is None or len(action_list) == 0:
            return
        env = self._env
        env_ids, P, ctx, fns = self._ctx
        sample_spot, put, hide, moved, spot_ok = fns
        import time

        from scipy.spatial import cKDTree

        t0 = time.perf_counter()
        S = self._plan_sweep(env, action_list)
        S = S[S[:, 2] < ctx["table_z"] + 0.35]
        ctx["kd"] = cKDTree(S[:, :2]) if len(S) else None
        ctx["sweep_z"] = S[:, 2]
        placed = list(self.last_placement)
        before = {q["uid"] for q in placed}
        bad = [it for it in placed if not spot_ok(it["x"], it["y"], self._footprint[it["uid"]])]
        relocated, removed = [], []
        for it in bad:
            placed.remove(it)
        in_use = {it["uid"] for it in self.last_placement}
        for it in bad:
            again = sample_spot(it["uid"], placed, [[it["x"], it["y"], it["r"]]], tries=300)
            if again is None:
                hide(it)  # another item takes its place (the same item is moved without hiding, see _settle)
                # this item does not fit anywhere: use another library item that does (keeps the count)
                for uid in sorted(self._pool_uids, key=lambda u: (self._usage[u], random.random()))[:40]:
                    if uid in in_use:
                        continue
                    again = sample_spot(uid, placed, [], tries=100)
                    if again is not None:
                        in_use.add(uid)
                        break
            if again is None:
                removed.append(it["name"])
                continue
            put(again)
            placed.append(again)
            relocated.append(again["name"])
        if bad:
            env.sim.update(step=1)
            removed += self._settle(env, placed, fns, P, {})  # updates placed in place
        for it in placed:
            if it["name"] in relocated and it["uid"] not in before:
                self._usage[it["uid"]] += 1
        self.last_placement = placed
        self.last_relocated, self.last_removed_after_plan = relocated, removed
        self._ref = {it["uid"]: (it["name"], self._env.sim.get_rigid_object(it["uid"]).get_local_pose(
            to_matrix=True)[0].float().cpu().numpy()) for it in placed}
        self.last_moved, self._pushed = None, False
        if self._log_path:
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "requested": self.last_placement_requested, "carried": self.last_carried,
                    "relocated": relocated, "removed_reset": self.last_settle_removed,
                    "removed_after_plan": removed, "sweep_points": int(len(S)),
                    "after_plan_s": round(time.perf_counter() - t0, 2),
                    "table_z": ctx["table_z"], "region": ctx["region"],
                    "placed": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in it.items() if k != "uid"}
                               for it in placed]}) + "\n")
#######Task-aware distractors (all tasks)#######################################################################################################################################################################


#######Real-aligned click_bell collection###############################################################################



def _cb_grid9_counts(ledger_dir: str, cache: dict) -> tuple:
    """Saved / attempted episodes per grid9 cell over every ledger (*.jsonl) in ledger_dir, read incrementally
    (only complete lines). cache keeps the byte offset and the counts per file."""
    import glob

    for path in glob.glob(os.path.join(ledger_dir, "*.jsonl")):
        off, sv, at = cache.get(path, (0, [0] * 9, [0] * 9))
        try:
            with open(path, "rb") as f:
                f.seek(off)
                data = f.read()
        except OSError:
            continue
        end = data.rfind(b"\n")
        if end >= 0:
            for line in data[: end + 1].splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                c = rec.get("grid9_cell")
                if isinstance(c, int) and 0 <= c < 9:
                    at[c] += 1
                    sv[c] += int(bool(rec.get("saved")))
            off += end + 1
        cache[path] = (off, sv, at)
    saved, tried = [0] * 9, [0] * 9
    for _, sv, at in cache.values():
        saved = [a + b for a, b in zip(saved, sv)]
        tried = [a + b for a, b in zip(tried, at)]
    return saved, tried


def _point_in_polygon(x: float, y: float, poly) -> bool:
    inside, n = False, len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def cb_start_mode(env, env_ids, entity_cfg: SceneEntityCfg, p_zero: float = 0.7, zero_noise: float = 0.01) -> None:
    """click_bell start mode (run right after random_robot_qpos). Keeps the sampled right-arm start pose as
    env._cb_start_target; with p_zero puts both arms at the zero pose (+-zero_noise per joint) with both grippers
    fully open (env._cb_start_mode = "zero"), otherwise leaves the sampled start (env._cb_start_mode = "official")."""
    robot = env.sim.get_robot(entity_cfg.uid)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    rid = robot.get_joint_ids("right_arm", remove_mimic=True)
    lid = robot.get_joint_ids("left_arm", remove_mimic=True)
    q = robot.get_qpos()[env_ids].clone()
    env._cb_start_target = q[0, rid].cpu().numpy().astype(np.float64)
    if random.random() < p_zero:
        env._cb_start_mode = "zero"
        arm = list(lid) + list(rid)
        q[:, arm] = (torch.rand(len(env_ids), len(arm), device=q.device) * 2 - 1) * zero_noise
        lim = robot.body_data.qpos_limits[env_ids]
        for part in ("left_eef", "right_eef"):
            gids = list(robot.get_joint_ids(part))
            q[:, gids] = lim[:, gids, 1].to(q.dtype)
        robot.set_qpos(qpos=q, env_ids=env_ids, target=False)
        robot.set_qpos(qpos=q, env_ids=env_ids)
        env.sim.update(step=1)
    else:
        env._cb_start_mode = "official"


class place_bell_grid9(Functor):
    """Place the bell in the equal-area 3 x 3 grid of the reachable-and-visible region.

    ``region_file`` (JSON, path relative to the RoboSynChallenge dir or absolute): ``polygon`` [[x, y], ...]
    (region boundary), ``x_cuts`` [x0, x1, x2, x3] (3 rows, near -> far) and ``y_cuts`` [[y0, y1, y2, y3]] * 3
    (3 columns per row, right -> left). Cell = row * 3 + column.

    Every reset picks the cell with the fewest saved episodes, counted over all ledgers in the directory of the
    ``CB_LEDGER`` file (every worker of a run writes there), ties at random; the position is uniform inside the
    cell (rejection sampling in the cell box against the polygon). Without CB_LEDGER the cells go round in turn.
    With cell_from_seed (policy evaluation) the cell is env._robosyn_episode_seed % 9.
    Sets ``env._cb_cell`` / ``env._cb_grid9`` (cell index) and ``env._cb_bell_xy``."""

    def __init__(self, cfg: FunctorCfg, env):
        super().__init__(cfg, env)
        path = cfg.params["region_file"]
        if not os.path.isabs(path):
            path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), path)
        self._reg = json.load(open(path))
        self._cache = {}
        self._turn = 0

    def _cell_box(self, c):
        r, k = divmod(c, 3)
        xc, yc = self._reg["x_cuts"], self._reg["y_cuts"][r]
        return (xc[r], xc[r + 1]), (yc[k], yc[k + 1])

    def __call__(self, env, env_ids, entity_cfg: SceneEntityCfg, region_file: str, z: float = 0.83,
                 max_tries: int = 5000, cell_from_seed: bool = False):
        if entity_cfg.uid not in env.sim.get_articulation_uid_list():
            return
        art = env.sim.get_articulation(entity_cfg.uid)
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        led = os.environ.get("CB_LEDGER")
        seed = getattr(env, "_robosyn_episode_seed", None)
        if cell_from_seed and seed is not None:  # policy evaluation: the cell follows the episode seed (seed % 9)
            saved = [1] * 9
            saved[int(seed) % 9] = 0
        elif led:
            saved, tried = _cb_grid9_counts(os.path.dirname(os.path.abspath(led)), self._cache)
        else:
            saved = [0] * 9
            saved[self._turn % 9] = -1
            self._turn += 1
        m = min(saved)
        c = random.choice([i for i in range(9) if saved[i] == m])
        (x0, x1), (y0, y1) = self._cell_box(c)
        poly = self._reg["polygon"]
        for _ in range(max_tries):
            x, y = random.uniform(x0, x1), random.uniform(y0, y1)
            if _point_in_polygon(x, y, poly):
                break
        pose = art.get_local_pose()[env_ids].clone()
        for k in range(len(env_ids)):
            pose[k, 0], pose[k, 1], pose[k, 2] = x, y, z
        env._cb_cell = env._cb_grid9 = c
        env._cb_bell_xy = [float(x), float(y)]
        env._cb_grid9_saved = saved
        art.set_local_pose(pose, env_ids=env_ids)
        art.clear_dynamics(env_ids=env_ids)


class randomize_visual_material_modes(Functor):
    """Pick one material mode per call (so a whole object gets one look), then apply it with
    :class:`randomize_visual_material`. ``modes`` is a list of dicts with ``prob`` plus any
    randomize_visual_material params (p_original / p_library / p_solid, base_color_range, ...);
    ``gray_range: [lo, hi]`` builds a palette of neutral grays instead of a colour box.
    ``set_material: {VisualMaterialCfg fields}`` (rigid objects only) applies that fixed material instead, e.g. the
    glass set by a startup event: p_original restores the material captured when this functor was built, which is
    before the startup events run."""

    def __init__(self, cfg: FunctorCfg, env):
        super().__init__(cfg, env)
        from embodichain.lab.gym.envs.managers.randomization.visual import randomize_visual_material

        modes = cfg.params["modes"]
        self._probs = np.asarray([float(m["prob"]) for m in modes], dtype=float)
        self._probs /= self._probs.sum()
        self._inner = []
        self._set_mats, self._set_insts = {}, {}
        for m in modes:
            if "set_material" in m:
                self._inner.append(("set_material", deepcopy(m["set_material"])))
                continue
            p = {k: v for k, v in m.items() if k not in ("prob", "gray_range")}
            p["entity_cfg"] = deepcopy(cfg.params["entity_cfg"])
            inner = randomize_visual_material(FunctorCfg(func=randomize_visual_material, params=p), env)
            if "gray_range" in m:
                lo, hi = m["gray_range"]
                n = int(p.get("solid_texture_count", 32))
                key = f"__cb_gray_{lo}_{hi}_{n}"
                cache = env.sim.get_texture_cache()
                if key not in cache:
                    levels = np.linspace(lo, hi, n)
                    dexsim_env = env.sim.get_env()
                    texs = []
                    for v in levels:
                        c = np.full((2, 2, 4), 255, dtype=np.uint8)
                        c[..., :3] = int(round(v * 255))
                        texs.append(dexsim_env.create_color_texture(c, has_alpha=True))
                    env.sim.set_texture_cache(key, texs)
                inner._solid_textures = env.sim.get_texture_cache(key)
            call_p = {k: v for k, v in p.items() if k not in ("entity_cfg",)}
            self._inner.append((inner, call_p))

    def _set_material(self, env, env_ids, uid, i, mat_cfg):
        """Attach a fixed material; one instance per env, created on first use and re-attached afterwards (the
        interval event fires every few steps, so creating a new instance each time would pile them up)."""
        obj = env.sim.get_rigid_object(uid)
        ids = range(env.num_envs) if env_ids is None else [int(e) for e in env_ids]
        for env_idx in ids:
            inst = self._set_insts.get((i, env_idx))
            if inst is None:
                if i not in self._set_mats:
                    mc = VisualMaterialCfg.from_dict(dict(mat_cfg))
                    if not mc.uid or mc.uid == "default_mat":
                        mc.uid = f"{uid}_mode{i}_mat"
                    self._set_mats[i] = env.sim.create_visual_material(mc)
                obj.set_visual_material(self._set_mats[i], env_ids=[env_idx])
                self._set_insts[(i, env_idx)] = obj._visual_material[env_idx]
            else:
                obj._entities[env_idx].set_material(inst.mat)
                obj._visual_material[env_idx] = inst

    def __call__(self, env, env_ids, entity_cfg, modes, **_):
        i = int(np.random.choice(len(self._inner), p=self._probs))
        inner, p = self._inner[i]
        if inner == "set_material":
            self._set_material(env, env_ids, entity_cfg.uid, i, p)
        else:
            inner(env, env_ids, entity_cfg=inner.entity_cfg, **p)
        env._cb_material_modes = {**getattr(env, "_cb_material_modes", {}), entity_cfg.uid: i}


def set_gripper_drive(env, env_ids, entity_cfg: SceneEntityCfg, part: str = "right_eef", stiffness: float = 2e4,
                      damping: float = 7e2, max_effort: float = 200.0) -> None:
    """Stiffer gripper drive for one gripper (click_bell grid9, 11-10): with the default 2e3 / 40 N drive the button
    wedges between the closed fingertips and pushes them up to 18 mm apart during the press; the real gripper stays
    closed. Applied to both finger joints of `part` only; the robot config and other tasks are unchanged."""
    robot = env.sim.get_robot(entity_cfg.uid)
    jids = robot.get_joint_ids(part)
    n = len(jids)
    full = lambda v: torch.full((1, n), float(v), device=env.device)
    robot.set_joint_drive(stiffness=full(stiffness), damping=full(damping), max_effort=full(max_effort),
                          drive_type="force", joint_ids=jids)


#######Real-aligned table_rearrangement collection######################################################################
from embodichain.lab.gym.envs.managers.cfg import SceneEntityCfg as _SceneEntityCfg  # noqa: F401
from embodichain.utils.math import quat_from_euler_xyz, quat_mul

# utensil mesh facts (local frame, unit scale): long axis +x = head (bowl / tines); half height for resting on the table
TR_UTENSIL = {
    # remodelled from the real utensils (11-11, assets/tableware_real/*_real.ply): real length and outline, exported
    # lying upside down as on the real table (bowl / tines down, neck arched 7 mm / 10.6 mm above the table)
    "spoon": {"head_x": 0.1075, "head_len": 0.0600, "half_h": 0.00765, "half_len": 0.1075},
    "fork": {"head_x": 0.1090, "head_len": 0.0720, "half_h": 0.00885, "half_len": 0.1090},
}
# (user 11-11 23:4x) face-up variant: the mesh turned over about its long axis and settled on its convex hull
# (work/utensil_size/codex_v3/*_faceup_R.npy): the head ends ~4 deg up, the neck 1-5 mm above the table. Rotation
# (w, x, y, z) and the origin height above the table at unit scale.
TR_FACEUP = {
    "spoon": {"quat": (-0.002751, 0.99939, 0.0, 0.034823), "z0": 0.002693},
    "fork": {"quat": (-0.002411, 0.999424, 0.0, 0.033847), "z0": 0.005085},
}
TR_PLATE_RADIUS = 0.090  # 3_center.ply at body scale 0.001
TR_PLATE_HALF_H = 0.0169


def _tr_seg_dist(c, yaw, half_len, p):
    """Distance from point p to the utensil axis segment centred at c with heading yaw."""
    u = np.array([math.cos(yaw), math.sin(yaw)])
    t = float(np.clip(np.dot(p - c, u), -half_len, half_len))
    return float(np.linalg.norm(p - (c + t * u)))


def randomize_robot_qpos_uniform(env, env_ids, entity_cfg: SceneEntityCfg, mean: list, half: list, joint_ids: list) -> None:
    """Set the given robot joints to mean + U(-half, half) (absolute)."""
    robot = env.sim.get_robot(entity_cfg.uid)
    m, h = np.asarray(mean, dtype=np.float64), np.asarray(half, dtype=np.float64)
    q = m + np.random.uniform(-1.0, 1.0, len(m)) * h
    qt = torch.as_tensor(q, dtype=torch.float32, device=env.device)[None]
    robot.set_qpos(qpos=qt, joint_ids=joint_ids, target=False)
    robot.set_qpos(qpos=qt, joint_ids=joint_ids)
    env.sim.update(step=1)


def tr_start_zero(env, env_ids, entity_cfg: SceneEntityCfg, zero_noise: float = 0.02) -> None:
    """Zero-pose start (user, 11-10: the real robot starts every trial at zero with both grippers open).
    Keeps the arm joints sampled by the preceding start-pose event as env._tr_start_target (per side), then puts
    both arms at zero (+-zero_noise per joint) with both grippers fully open (env._tr_g0 = 1.0)."""
    robot = env.sim.get_robot(entity_cfg.uid)
    target, g0 = {}, {}
    q = robot.get_qpos()[0].cpu().numpy()
    for side in ("left", "right"):
        aids = robot.get_joint_ids(f"{side}_arm", remove_mimic=True)
        target[side] = q[aids].astype(np.float64).tolist()
        z = np.random.uniform(-zero_noise, zero_noise, len(aids))
        qt = torch.as_tensor(z, dtype=torch.float32, device=env.device)[None]
        robot.set_qpos(qpos=qt, joint_ids=aids, target=False)
        robot.set_qpos(qpos=qt, joint_ids=aids)
        gids = robot.get_joint_ids(f"{side}_eef")
        lim = robot.body_data.qpos_limits[0, gids].cpu()
        gq = lim[:, 1].to(env.device)[None]
        robot.set_qpos(qpos=gq, joint_ids=gids, target=False)
        robot.set_qpos(qpos=gq, joint_ids=gids)
        g0[side] = 1.0
    env.sim.update(step=2)
    env._tr_start_target, env._tr_g0, env._tr_start_mode = target, g0, "zero"


import glob  # noqa: E402

#######table_rearrangement grid9 layout (user, 11-11): one equal-area 3x3 grid per object, ledger-balanced##########
_TR9_CAM = {"eye": np.array([0.257046, 0.049382, 1.459689]), "tgt": np.array([0.599275, 0.044517, 0.520085]),
            "up": np.array([0.939547, -0.010356, 0.342262]), "fx": 606.315186, "fy": 606.100952, "cx": 320.549316,
            "cy": 245.877106, "w": 640, "h": 480}


def _tr9_cam_jitter(env):
    """Eye and target x/y ranges of the top-camera extrinsics randomization in the env config
    (random_camera_high_extrinsics), ((eye_lo, eye_hi), (target_lo, target_hi)); zeros when it is not configured."""
    ev = getattr(getattr(getattr(env, "cfg", None), "events", None), "random_camera_high_extrinsics", None)
    p = getattr(ev, "params", None) or {}

    def xy(key):
        r = p.get(key)
        return ((float(r[0][0]), float(r[0][1])), (float(r[1][0]), float(r[1][1]))) if r else ((0.0, 0.0), (0.0, 0.0))
    return xy("eye_range"), xy("target_range")


def _tr9_cams(n=200, seed=0, jit=None):
    """Random top cameras for the visibility rule: eye z +-5 cm, fx/fy +-20 px, plus the eye / target x-y jitter of
    the config (jit from _tr9_cam_jitter; none: the cameras of the first version, same draws)."""
    rng = np.random.default_rng(seed); c = _TR9_CAM; out = []
    (elo, ehi), (tlo, thi) = jit or (((0.0, 0.0), (0.0, 0.0)), ((0.0, 0.0), (0.0, 0.0)))
    moved = any(v != 0.0 for v in elo + ehi + tlo + thi)
    for _ in range(n):
        e = c["eye"] + np.array([0.0, 0.0, rng.uniform(-0.05, 0.05)])
        t = c["tgt"]
        if moved:
            e = e + np.array([rng.uniform(elo[0], ehi[0]), rng.uniform(elo[1], ehi[1]), 0.0])
            t = t + np.array([rng.uniform(tlo[0], thi[0]), rng.uniform(tlo[1], thi[1]), 0.0])
        f = (t - e) / np.linalg.norm(t - e); r = np.cross(f, c["up"]); r /= np.linalg.norm(r); d = np.cross(f, r)
        out.append((e, f, r, d, c["fx"] + rng.uniform(-20, 20), c["fy"] + rng.uniform(-20, 20)))
    return out


_TR9_CAMS = {}


def _tr9_visible_frac(points, jit=None):
    key = jit or None
    if key not in _TR9_CAMS:
        _TR9_CAMS[key] = _tr9_cams(jit=jit)
    cams = _TR9_CAMS[key]
    c, n = _TR9_CAM, 0
    for e, f, r, d, fx, fy in cams:
        v = points - e; z = v @ f
        u = c["cx"] + fx * (v @ r) / z; w = c["cy"] + fy * (v @ d) / z
        n += int(min(u.min(), (c["w"] - 1 - u).min(), w.min(), (c["h"] - 1 - w).min()) >= 0 and (z > 0).all())
    return n / len(cams)


def _tr9_utensil_points(c, yaw, half_len, half_w, z):
    al = np.array([1, 1, -1, -1, 0.5, 0.5]) * half_len; ac = np.array([1, -1, 0.15, -0.15, 1, -1]) * half_w
    cs, sn = math.cos(yaw), math.sin(yaw)
    return np.stack([c[0] + al * cs - ac * sn, c[1] + al * sn + ac * cs, np.full(6, z)], 1)


def _tr9_counts(ledger_dir, cache):
    """Saved episodes per object cell from all ledgers in ledger_dir (read incrementally)."""
    for f in glob.glob(os.path.join(ledger_dir, "*.jsonl")):
        off = cache.setdefault(("off", f), 0)
        try:
            with open(f) as fh:
                fh.seek(off)
                for line in fh:
                    if not line.endswith("\n"):
                        break
                    off += len(line.encode())
                    r = json.loads(line)
                    cells = ((r.get("meta") or {}).get("cells")) if r.get("saved") else None
                    if cells:
                        for obj, k in cells.items():
                            cache.setdefault(obj, [0] * 9)[int(k)] += 1
        except OSError:
            continue
        cache[("off", f)] = off
    return {o: list(cache.get(o, [0] * 9)) for o in ("plate", "spoon", "fork")}


class place_table_grid9(Functor):
    """Table layout on one equal-area 3x3 grid per object (plate centre box, spoon region left, fork region right;
    region_file from work/sim_collect/tr_range/layout_grid9.json). Each episode: the least-filled plate cell (saved
    episodes counted from the TR_LEDGER directory), plate centre uniform in it; then the least-filled spoon cell that
    admits a valid spot, then the fork the same: spoon left of the plate (dy >= dy_min), fork right, utensil axis
    >= plate rim + clear, spoon-fork >= sep, the whole utensil visible in >= 90% of random top cameras.
    Spoon always on the left, fork on the right. Stores the layout (sides, scales, plate position, cells) in env._tr."""

    def __init__(self, cfg: FunctorCfg, env):
        super().__init__(cfg, env)
        path = cfg.params["region_file"]
        if not os.path.isabs(path):
            path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), path)
        self.reg = json.load(open(path))
        from matplotlib.path import Path as _P
        self.poly = {u: _P(np.array(self.reg[f"{u}_polygon"])) for u in ("spoon", "fork")}
        self.cache = {}

    def _box(self, u, k):
        r, c = divmod(k, 3)
        if u == "plate":
            x0, x1, y0, y1 = self.reg["plate_box"]
            xs, ys = np.linspace(x0, x1, 4), np.linspace(y0, y1, 4)
            return (xs[r], xs[r + 1]), (ys[c], ys[c + 1])
        cc = self.reg["cells"][u]
        return (cc["x_cuts"][r], cc["x_cuts"][r + 1]), (cc["y_cuts"][r][c], cc["y_cuts"][r][c + 1])

    def _in_region(self, u, p):
        if not self.poly[u].contains_point(p):
            return False
        pb, dy = self.reg["plate_box"], self.reg["dy_min"]
        return p[1] >= pb[2] + dy + 0.02 if u == "spoon" else p[1] <= pb[3] - dy - 0.02

    def __call__(self, env, env_ids, scale_range: list = (0.9, 1.1), yaw: float = 45.0, clear: float = 0.03,
                 sep: float = 0.25, table_z: float = 0.825, max_plate_tries: int = 50, tries_per_cell: int = 40,
                 center_clear: float | None = None, seg_clear: float = 0.01, plate_z_scale: float = 1.0,
                 extra_prob: float = 0.2, extra_box: list = ((0.72, -0.25), (0.85, 0.25)),
                 base_scale: dict | None = None, region_file: str = "", flip_prob: float = 0.0) -> None:
        base_scale = base_scale or {"plate": 0.001, "fork": 1.0, "spoon": 1.0}
        led = os.environ.get("TR_LEDGER")
        cnt = _tr9_counts(os.path.dirname(os.path.abspath(led)), self.cache) if led else {o: [0] * 9 for o in ("plate", "spoon", "fork")}
        kp = random.choice([k for k in range(9) if cnt["plate"][k] == min(cnt["plate"])])
        sc = {u: random.uniform(*scale_range) for u in ("plate", "fork", "spoon")}
        plate_r = TR_PLATE_RADIUS * sc["plate"]
        placed = None
        for _ in range(max_plate_tries):
            (x0, x1), (y0, y1) = self._box("plate", kp)
            pc = np.array([random.uniform(x0, x1), random.uniform(y0, y1)])
            got = {}
            for u, sgn in (("spoon", 1.0), ("fork", -1.0)):
                g = TR_UTENSIL[u]
                for k in sorted(range(9), key=lambda k: (cnt[u][k], random.random())):
                    (a0, a1), (b0, b1) = self._box(u, k)
                    for _t in range(tries_per_cell):
                        c = np.array([random.uniform(a0, a1), random.uniform(b0, b1)])
                        if not self._in_region(u, c) or sgn * (c[1] - pc[1]) < self.reg["dy_min"]:
                            continue
                        yw = math.radians(random.uniform(-yaw, yaw))
                        if center_clear is not None:  # clearance standard (11-11): utensil centre (~ grasp point) >= rim + center_clear,
                            # the whole utensil >= seg_clear outside the rim
                            if (np.linalg.norm(c - pc) < plate_r + center_clear
                                    or _tr_seg_dist(c, yw, g["half_len"] * sc[u], pc) < plate_r + 0.012 * sc[u] + seg_clear):
                                continue
                        elif _tr_seg_dist(c, yw, g["half_len"] * sc[u], pc) < plate_r + clear + 0.012 * sc[u]:
                            continue
                        if u == "fork" and np.linalg.norm(c - got["spoon"][0]) < sep:
                            continue
                        pts = _tr9_utensil_points(c, yw, g["half_len"] * sc[u], (0.025 if u == "spoon" else 0.0155) * sc[u], table_z + 0.015)
                        if _tr9_visible_frac(pts, _tr9_cam_jitter(env)) < 0.9:
                            continue
                        got[u] = (c, yw, k)
                        break
                    if u in got:
                        break
                if u not in got:
                    break
            if len(got) == 2:
                placed = got
                break
        if placed is None:  # cannot happen with the simulated regions; keep the episode valid with the last plate cell
            raise RuntimeError("place_table_grid9: no valid layout")
        dev = env.device; ids = torch.tensor([0], device=dev)
        for u, s in sc.items():  # plate_z_scale: the plate (visual and collision) lowered to the real paper plate's height
            kz = plate_z_scale if u == "plate" else 1.0
            env.sim.get_rigid_object(u).set_body_scale(torch.tensor([[base_scale[u] * s, base_scale[u] * s, base_scale[u] * s * kz]]), env_ids=[0])
        plate = env.sim.get_rigid_object("plate")
        pp = plate.get_local_pose()[0:1].clone()
        pp[0, 0], pp[0, 1], pp[0, 2] = float(pc[0]), float(pc[1]), table_z + TR_PLATE_HALF_H * sc["plate"] * plate_z_scale + 0.001
        plate.set_local_pose(pp, env_ids=ids)
        info = {}
        for side, u in (("left", "spoon"), ("right", "fork")):
            c, yw, k = placed[u]
            obj = env.sim.get_rigid_object(u)
            pose = obj.get_local_pose()[0:1].clone()
            face_up = random.random() < flip_prob  # (user 11-11) each utensil face up with this probability
            q = torch.tensor(quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([yw])).reshape(-1), dtype=pose.dtype)
            z = table_z + TR_UTENSIL[u]["half_h"] * sc[u] + 0.001
            if face_up:
                q = quat_mul(q[None], torch.tensor(TR_FACEUP[u]["quat"], dtype=pose.dtype)[None]).reshape(-1)
                z = table_z + TR_FACEUP[u]["z0"] * sc[u] + 0.001
            pose[0, 0], pose[0, 1], pose[0, 2] = float(c[0]), float(c[1]), z
            pose[0, 3:7] = q.to(pose.device)
            obj.set_local_pose(pose, env_ids=ids); obj.clear_dynamics(env_ids=ids)
            info[side] = {"uid": u, "xy": c.tolist(), "yaw_deg": math.degrees(yw), "cell": k, "scale": sc[u], "face_up": bool(face_up)}
        extra = None
        for u in ("fork_extra", "spoon_extra"):
            if u in env.sim.get_rigid_object_uid_list():
                o = env.sim.get_rigid_object(u); pz = o.get_local_pose()[0:1].clone()
                pz[0, 0], pz[0, 1], pz[0, 2] = 0.5, 0.0, -10.0
                o.set_local_pose(pz, env_ids=ids)
        if random.random() < extra_prob:
            u = random.choice(["fork_extra", "spoon_extra"])
            if u in env.sim.get_rigid_object_uid_list():
                o = env.sim.get_rigid_object(u); g = TR_UTENSIL[u.split("_")[0]]
                for _ in range(200):
                    x, y = random.uniform(extra_box[0][0], extra_box[1][0]), random.uniform(extra_box[0][1], extra_box[1][1])
                    yw = math.radians(random.uniform(-180, 180))
                    if _tr_seg_dist(np.array([x, y]), yw, g["half_len"], pc) > plate_r + 0.03:
                        break
                pe = o.get_local_pose()[0:1].clone()
                q = torch.tensor(quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([yw])).reshape(-1), dtype=pe.dtype)
                pe[0, 0], pe[0, 1], pe[0, 2] = x, y, table_z + g["half_h"] + 0.001
                pe[0, 3:7] = q.to(pe.device)
                o.set_local_pose(pe, env_ids=ids); o.clear_dynamics(env_ids=ids)
                extra = {"uid": u, "xy": [x, y], "yaw_deg": math.degrees(yw)}
        env.sim.update(step=5)
        env._tr = {"left_uid": "spoon", "right_uid": "fork", "layout": "spoon_left", "plate_xy": [float(pc[0]), float(pc[1])],
                   "scales": sc, "plate_z_scale": float(plate_z_scale), "sides": info, "extra": extra, "cursor": {},
                   "cells": {"plate": int(kp), "spoon": int(placed["spoon"][2]), "fork": int(placed["fork"][2])}}


#######items_handover grid9 layout (11-12): one equal-area 3x3 grid for the pen and one for the holder, ledger-balanced#
IH_PEN_HALF, IH_PEN_R, IH_PEN_LYING_Z = 0.070, 0.0119, 0.012  # pen_real.ply at unit scale (thick-cap radius)
IH_HOLDER_R, IH_HOLDER_H = 0.0462, 0.0964  # PenHolder at body scale [0.56, 0.45, 0.56]


def _ih9_counts(ledger_dir, cache):
    """Saved episodes per pen / holder cell from all ledgers in ledger_dir (read incrementally)."""
    for f in glob.glob(os.path.join(ledger_dir, "*.jsonl")):
        off = cache.setdefault(("off", f), 0)
        try:
            with open(f) as fh:
                fh.seek(off)
                for line in fh:
                    if not line.endswith("\n"):
                        break
                    off += len(line.encode())
                    r = json.loads(line)
                    cells = ((r.get("meta") or {}).get("cells")) if r.get("saved") else None
                    if cells:
                        for obj, k in cells.items():
                            cache.setdefault(obj, [0] * 9)[int(k)] += 1
        except OSError:
            continue
        cache[("off", f)] = off
    return {o: list(cache.get(o, [0] * 9)) for o in ("pen", "holder")}


class place_items_handover_grid9(Functor):
    """items_handover layout. region_file (JSON): ``pen_polygon`` / ``holder_polygon`` [[x, y], ...] (pen centre,
    holder centre) and ``cells`` {pen|holder: {x_cuts: [4], y_cuts: [[4]] * 3}} (rows near -> far, columns right ->
    left). Each episode: the least-filled holder cell (saved episodes counted from the IH_LEDGER directory), holder
    uniform in it; then the least-filled pen cell that admits a valid spot: pen axis segment >= holder radius + clear
    from the holder centre, pen and holder visible in >= 90% of random top cameras. With ``"scan": true`` in the region
    file both are uniform in their polygons (range scan). Pen yaw (thick-cap direction) uniform in yaw_range, pen scale
    uniform in scale_range. Stores the layout in env._ih."""

    def __init__(self, cfg: FunctorCfg, env):
        super().__init__(cfg, env)
        path = cfg.params["region_file"]
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if not os.path.isabs(path):
            path = os.path.join(root, path)
        self.reg = json.load(open(path))
        from matplotlib.path import Path as _P
        self.poly = {u: _P(np.array(self.reg[f"{u}_polygon"])) for u in ("pen", "holder")}
        self.cache = {}
        self.root = root

    def _scan_point(self, env, scale_range, yaw_range, clear, table_z, holder_body_scale, holder_mesh):
        sp = self.reg["scan_points"]; pts = sp["points"]; half = sp.get("half_cell", 0.0125)  # points: [[object, x, y], ...]
        k = getattr(self, "_scan_k", 0); self._scan_k = k + 1
        if k >= len(pts):
            raise RuntimeError("place_items_handover_grid9: scan points exhausted")
        u = pts[k][0]; c0 = np.array(pts[k][1:3], dtype=float)
        other = "holder" if u == "pen" else "pen"
        s = random.uniform(*scale_range)
        got = None
        for _ in range(300):
            p_u = c0 + np.array([random.uniform(-half, half), random.uniform(-half, half)])
            p_o = self._draw(other, 0, True)
            if p_o is None:
                continue
            pc, h = (p_u, p_o) if u == "pen" else (p_o, p_u)
            yw = math.radians(random.uniform(*yaw_range))
            if _tr_seg_dist(pc, yw, IH_PEN_HALF * s, h) < IH_HOLDER_R + clear:
                continue
            got = (h, pc, yw)
            break
        skip = None if got is not None else "no_layout"
        if got is None:  # keep the episode alive: put the pair somewhere valid and mark the point as skipped
            h, pc, yw = np.array(self.reg["holder_polygon"]).mean(0), np.array(self.reg["pen_polygon"]).mean(0), 0.0
        self._apply(env, s, pc, yw, h, table_z, holder_body_scale, holder_mesh, None)
        env._ih["scan"] = {"object": u, "k": k, "cell": pts[k], "skip": skip}

    def _box(self, u, k):
        r, c = divmod(k, 3)
        cc = self.reg["cells"][u]
        return (cc["x_cuts"][r], cc["x_cuts"][r + 1]), (cc["y_cuts"][r][c], cc["y_cuts"][r][c + 1])

    def _bbox(self, u):
        v = np.array(self.reg[f"{u}_polygon"])
        return (v[:, 0].min(), v[:, 0].max()), (v[:, 1].min(), v[:, 1].max())

    def _draw(self, u, k, scan, tries=60):
        (x0, x1), (y0, y1) = self._bbox(u) if scan else self._box(u, k)
        for _ in range(tries):
            p = np.array([random.uniform(x0, x1), random.uniform(y0, y1)])
            if self.poly[u].contains_point(p):
                return p
        return None

    def __call__(self, env, env_ids, scale_range: list = (0.95, 1.05), yaw_range: list = (-30.0, 35.0), clear: float = 0.06,
                 table_z: float = 0.825, holder_body_scale: list = (0.56, 0.45, 0.56), holder_mesh: str = "assets/PenHolder/pen_holder.obj",
                 region_file: str = "", max_tries: int = 200) -> None:
        scan = bool(self.reg.get("scan"))
        if self.reg.get("scan_points"):  # ring scan: one object at the next listed point (+- half a cell), the other in its polygon
            return self._scan_point(env, scale_range, yaw_range, clear, table_z, holder_body_scale, holder_mesh)
        led = os.environ.get("IH_LEDGER")
        cnt = _ih9_counts(os.path.dirname(os.path.abspath(led)), self.cache) if led else {o: [0] * 9 for o in ("pen", "holder")}
        s = random.uniform(*scale_range)
        got = None
        for _ in range(max_tries):
            kh = random.choice([k for k in range(9) if cnt["holder"][k] == min(cnt["holder"])])
            h = self._draw("holder", kh, scan)
            if h is None:
                continue
            for kp in sorted(range(9), key=lambda k: (cnt["pen"][k], random.random())):
                pc = self._draw("pen", kp, scan, tries=30)
                if pc is None:
                    continue
                yw = math.radians(random.uniform(*yaw_range))
                if _tr_seg_dist(pc, yw, IH_PEN_HALF * s, h) < IH_HOLDER_R + clear:
                    continue
                pts = _tr9_utensil_points(pc, yw, IH_PEN_HALF * s, IH_PEN_R * s, table_z + 0.012)
                ang = np.linspace(0, 2 * math.pi, 8, endpoint=False)
                hp = np.stack([h[0] + IH_HOLDER_R * np.cos(ang), h[1] + IH_HOLDER_R * np.sin(ang), np.full(8, table_z + IH_HOLDER_H)], 1)
                if _tr9_visible_frac(np.concatenate([pts, hp], 0), _tr9_cam_jitter(env)) < 0.9:
                    continue
                got = (h, kh, pc, yw, kp)
                break
            if got is not None:
                break
        if got is None:
            raise RuntimeError("place_items_handover_grid9: no valid layout")
        h, kh, pc, yw, kp = got
        self._apply(env, s, pc, yw, h, table_z, holder_body_scale, holder_mesh, None if scan else {"pen": int(kp), "holder": int(kh)})

    def _apply(self, env, s, pc, yw, h, table_z, holder_body_scale, holder_mesh, cells):
        ids = torch.tensor([0], device=env.device)
        pen = env.sim.get_rigid_object("pen")
        pen.set_body_scale(torch.tensor([[s, s, s]]), env_ids=[0])
        pp = pen.get_local_pose()[0:1].clone()
        q = torch.tensor(quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([yw])).reshape(-1), dtype=pp.dtype)
        pp[0, 0], pp[0, 1], pp[0, 2] = float(pc[0]), float(pc[1]), table_z + IH_PEN_LYING_Z * s + 0.001
        pp[0, 3:7] = q.to(pp.device)
        pen.set_local_pose(pp, env_ids=ids); pen.clear_dynamics(env_ids=ids)
        hol = env.sim.get_rigid_object("holder")
        hq = hol.get_local_pose()[0:1].clone()
        hy = math.radians(random.uniform(-180, 180))
        qh = quat_mul(quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([hy])).reshape(1, 4),
                      quat_from_euler_xyz(torch.tensor([math.pi / 2]), torch.tensor([0.0]), torch.tensor([0.0])).reshape(1, 4)).reshape(-1)
        hq[0, 0], hq[0, 1], hq[0, 2] = float(h[0]), float(h[1]), table_z + 0.0015
        hq[0, 3:7] = qh.to(hq.dtype).to(hq.device)
        hol.set_local_pose(hq, env_ids=ids); hol.clear_dynamics(env_ids=ids)
        env.sim.update(step=5)
        mesh = holder_mesh if os.path.isabs(holder_mesh) else os.path.join(self.root, holder_mesh)
        env._ih = {"pen_xy": pc.tolist(), "pen_yaw_deg": math.degrees(yw), "pen_scale": s, "holder_xy": h.tolist(),
                   "holder_yaw_deg": math.degrees(hy), "holder_scale": 1.0, "holder_mesh": mesh,
                   "holder_body_scale": list(holder_body_scale), "cells": cells}

# manipulate_pipette grid9: new 38 mm body, paired real expert, task-local layout and mass sampling.
# pipette outline for the visibility rule in its root frame (x towards the button cap, z up; the root lies 1.7 cm above
# the table): button cap end, finger hook and ejector corners, wide body, tip; from the pipette_real meshes (11-12)
_PIP9_OUTLINE = np.array([[0.080, 0.0126, 0.013], [0.080, -0.0126, 0.013], [0.036, 0.045, 0.016], [0.036, -0.0345, 0.016],
                          [-0.065, 0.019, 0.016], [-0.065, -0.019, 0.016], [-0.165, 0.003, 0.0], [-0.165, -0.003, 0.0]])


class place_manipulate_pipette_grid9(Functor):
    """Use scanned polygons and equal-area cells; keep scans and collection on the same layout sampler."""
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        from pathlib import Path
        self.root=Path(__file__).resolve().parents[2]
        p=Path(cfg.params['region_file']);p=p if p.is_absolute() else self.root/p
        self.reg=json.loads(p.read_text());self.cache={}
        from matplotlib.path import Path as Polygon
        self.poly={u:Polygon(np.array(self.reg[u+'_polygon'])) for u in ('pipette','beaker')}
    def draw(self,u,k,scan):
        v=np.array(self.reg[u+'_polygon'])
        if scan:lo,hi=v.min(0),v.max(0)
        else:
            row,col=divmod(k,3);cc=self.reg['cells'][u]
            lo=np.array([cc['x_cuts'][row],cc['y_cuts'][row][col]])
            hi=np.array([cc['x_cuts'][row+1],cc['y_cuts'][row][col+1]])
        for _ in range(200):
            p=np.random.uniform(lo,hi)
            if self.poly[u].contains_point(p):return p
        return None
    def __call__(self,env,env_ids,region_file='',table_z=.825,mass_range=(.06,.12),yaw_range=(-30.,30.),max_tries=500,visible_min=.9):
        scan=self.reg.get('scan',False);fixed=os.environ.get('PIP_CELL')
        counts={u:[0]*9 for u in ('pipette','beaker')}
        led=os.environ.get('PIP_LEDGER')
        if led and os.path.isdir(os.path.dirname(led)):
            for f in glob.glob(os.path.join(os.path.dirname(led),'*.jsonl')):
                with open(f) as h:
                    for line in h:
                        try:r=json.loads(line)
                        except ValueError:continue
                        if not r.get('saved'):continue
                        for u,k in (r.get('meta',{}).get('cells') or {}).items():
                            if u in counts:counts[u][int(k)]+=1
        got=None;scan_rec=None
        sp=self.reg.get('scan_points')
        if sp:  # ring/inner scan: one object at the next listed point (+- half a cell), the other in its polygon; no visibility filter
            k=getattr(self,'_scan_k',0);self._scan_k=k+1
            if k>=len(sp['points']):raise RuntimeError('pipette grid9: scan points exhausted')
            u,x,y=sp['points'][k][0],float(sp['points'][k][1]),float(sp['points'][k][2]);h=sp.get('half_cell',.0125)
            other='beaker' if u=='pipette' else 'pipette'
            for _ in range(300):
                pu=np.array([x,y])+np.random.uniform(-h,h,2);po=self.draw(other,0,True)
                if po is None:continue
                pc,bc=(pu,po) if u=='pipette' else (po,pu)
                yaw=math.radians(random.uniform(*yaw_range));ux=np.array([math.cos(yaw),math.sin(yaw)])
                if _tr_seg_dist(pc-.0425*ux,yaw,.1225,bc)<.045+.06:continue
                got=pc,bc,yaw,None;break
            scan_rec={'object':u,'k':k,'cell':sp['points'][k],'skip':None if got else 'no_layout'}
            if got is None:
                v1,v2=np.array(self.reg['pipette_polygon']).mean(0),np.array(self.reg['beaker_polygon']).mean(0);got=v1,v2,0.,None
        for _ in range(0 if got is not None else max_tries):
            cells={u:int(fixed) if fixed is not None else random.choice([k for k in range(9) if counts[u][k]==min(counts[u])]) for u in counts}
            pc=self.draw('pipette',cells['pipette'],scan);bc=self.draw('beaker',cells['beaker'],scan)
            if pc is None or bc is None:continue
            yaw=math.radians(random.uniform(*yaw_range));ux=np.array([math.cos(yaw),math.sin(yaw)])
            # Asymmetric body extent: -165 mm tip to +80 mm cap, with the root at the grip centre.
            mid=pc-.0425*ux
            if _tr_seg_dist(mid,yaw,.1225,bc)<.045+.06:continue
            O=_PIP9_OUTLINE;cy,sy=math.cos(yaw),math.sin(yaw)
            pts=np.stack([pc[0]+O[:,0]*cy-O[:,1]*sy,pc[1]+O[:,0]*sy+O[:,1]*cy,table_z+.017+O[:,2]],1)
            # beaker rim: the scaled mesh (x1.33, x1.33, x1.5) is r 4.32 cm, its top settles 11.0 cm above the table
            ang=np.linspace(0,2*math.pi,16,endpoint=False)
            bp=np.stack([bc[0]+.0432*np.cos(ang),bc[1]+.0432*np.sin(ang),np.full(16,table_z+.110)],1)
            if _tr9_visible_frac(np.concatenate([pts,bp]),_tr9_cam_jitter(env))<visible_min:continue  # share of the top cameras that see both whole
            got=pc,bc,yaw,cells;break
        if got is None:raise RuntimeError('pipette grid9: no visible separated layout')
        pc,bc,yaw,cells=got;ids=[0]
        gun=env.sim.get_articulation('pipette');pose=gun.get_local_pose()[0:1].clone()
        pose[0,:3]=torch.tensor([*pc,table_z+.017],dtype=pose.dtype,device=pose.device)
        pose[0,3:7]=quat_from_euler_xyz(torch.tensor([0.]),torch.tensor([0.]),torch.tensor([yaw])).reshape(-1).to(pose)
        gun.set_local_pose(pose,env_ids=ids);gun.set_qpos(torch.zeros((1,1),device=env.device));gun.set_qvel(torch.zeros((1,1),device=env.device));gun.set_qpos(torch.zeros((1,1),device=env.device),target=True)
        mass=random.uniform(*mass_range);gun._entities[0].get_physical_body('root').set_mass(float(mass))  # Articulation.set_mass calls a dexsim method that does not exist
        cup=env.sim.get_rigid_object('beaker1');pose=cup.get_local_pose()[0:1].clone();hy=random.uniform(-math.pi,math.pi)
        pose[0,:3]=torch.tensor([*bc,table_z+.005],dtype=pose.dtype,device=pose.device)
        pose[0,3:7]=quat_from_euler_xyz(torch.tensor([0.]),torch.tensor([0.]),torch.tensor([hy])).reshape(-1).to(pose)
        cup.set_local_pose(pose,env_ids=ids);cup.clear_dynamics(env_ids=ids)
        env.sim.update(step=10)
        env._pip={'pipette_xy':pc.tolist(),'beaker_xy':bc.tolist(),'pipette_yaw_deg':math.degrees(yaw),'mass_kg':mass,'beaker_scale':[1.33,1.33,1.5],'cells':None if (scan or cells is None) else cells}
        if scan_rec is not None:env._pip['scan']=scan_rec


# handle_basket real-aligned collection (zero start, milk / basket layout)
from .hb_events import hb_start_zero, place_handle_basket  # noqa: E402,F401

# Sample Loading grid9: isolated task-specific placement, no changes to other layouts.
def place_sample_loading_grid9(env, env_ids, region_file: str, table_z: float = 0.825, min_gap: float = 0.065):
    from robosynchallenge.tasks.sample_loading.layout import place
    return place(env, env_ids, region_file, table_z, min_gap)


#######item_assembly grid9 layout (2026-11-13): one equal-area 3x3 grid per tube, ledger-balanced##########
def place_item_assembly_grid9(env, env_ids, region_file: str = "configs/item_assembly/grid9/region.json", table_z: float = 0.825):
    from robosynchallenge.tasks.item_assembly.layout import place_layout

    return place_layout(env, env_ids, region_file=region_file, table_z=table_z)


# Drawer-only grid9 layout; existing task events above are unchanged.
from robosynchallenge.tasks.drawer_open_place.drawer_layout import place_drawer_grid9  # noqa: E402


# mixer_operating grid9 layout (beaker / mixer over balanced 3x3 grids)
from robosynchallenge.tasks.mixer_operating.placement import place_mixer_grid9  # noqa: E402,F401

# water_pouring grid9 (tasks/water_pouring): placement, bottle looks, distractors swept by every planned step
from robosynchallenge.tasks.water_pouring.grid9_scene import place_water_grid9, randomize_water_bottle_looks  # noqa: E402,F401
from robosynchallenge.tasks.water_pouring.grid9_distractors import place_water_distractors  # noqa: E402,F401
