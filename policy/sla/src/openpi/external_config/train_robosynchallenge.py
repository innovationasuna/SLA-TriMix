"""RoboSynChallenge stage 1: one SLA model for all 10 competition tasks, trained on 10 tasks x 900 simulated
episodes from SLA_base (sla_robosynchallenge_sim10).

Everything except the data is SLA's released real-world recipe (train_real_world_handover_vegetable.py): pi0.5 on
SLA_base, Piper transforms in joint space (delta joint actions, absolute grippers), quantile normalization, OmniVGGT
alignment, state dropout 0.25, EMA 0.999, batch 64, default optimizer and learning-rate schedule. The mixed-source
layout follows SLA's pretrain.py (MixedLeRobotDataConfig, fast_local_loading).

Ours:
  - data mapping: our 14-dim joint datasets (LeRobot v2.1, 10 Hz): observation.qpos [14] = left 6 joints + gripper,
    right 6 joints + gripper; action [14] in the same layout; grippers 0 = closed, 1 = open (so unified_gripper,
    which remaps Piper's 0-100 gripper units, stays off); cameras cam_high / cam_left_wrist / cam_right_wrist.
  - sources: one dataset directory per task; weight = 1 / (task frames), so every task is drawn equally often
    (SLA's mixed sampler draws a source with probability frames * weight).
  - normalization: as SLA does it, statistics of this config's own training data, computed by
    scripts/compute_norm_stats.py --config-name sla_robosynchallenge_sim10 (all frames, weighted as the mixed sampler
    draws them, per dim) into assets/sla_robosynchallenge_sim10/.
  - length: 30k steps, a checkpoint every 5k steps, all kept.
"""

from openpi.training.config import (
    AssetsConfig,
    DataConfig,
    LeRobotPiperDataConfig,
    MixedDataSourceConfig,
    MixedLeRobotDataConfig,
    TrainConfig,
    pi0_config,
)
from openpi.training import weight_loaders
import openpi.transforms as _transforms

_ROOT = "/workspace/robosyn/RoboSynChallenge"  # H200

# Dataset keys -> the keys PiperInputs reads (joint mode).
_REPACK = _transforms.Group(
    inputs=[
        _transforms.RepackTransform({
            "images": {
                "cam_high": "cam_high.color",
                "cam_left_wrist": "cam_left_wrist.color",
                "cam_right_wrist": "cam_right_wrist.color",
            },
            "joint_state": "observation.qpos",
            "joint_actions": "action",
            "prompt": "prompt",
        })
    ]
)


def _source(name, repo_id, frames):
    return MixedDataSourceConfig(
        name=name,
        weight=1 / frames,
        data_factory=LeRobotPiperDataConfig(
            repo_id=repo_id,
            repack_transforms=_REPACK,
            action_sequence_keys=("action",),  # our datasets have no "action.ee_pose"
            use_eef_action=False,
            use_so3_rpy=False,
            unified_gripper=False,
            use_quantile_norm=True,
            base_config=DataConfig(prompt_from_task=True),
        ),
    )


# task, dataset directory, frames (meta/info.json total_frames)
_SIM10 = (
    ("table_rearrangement", f"{_ROOT}/outputs/sim_finalize_900/table_rearrangement_grid9/qpos14", 366_364),
    ("click_bell", f"{_ROOT}/outputs/sim_finalize_900/click_bell_grid9/qpos14", 175_651),
    ("manipulate_pipette", f"{_ROOT}/outputs/sim_finalize_900/manipulate_pipette_grid9/qpos14", 387_745),
    ("handle_basket", f"{_ROOT}/outputs/sim_finalize_900/handle_basket_grid9/qpos14", 341_646),
    ("sample_loading", f"{_ROOT}/outputs/sim_finalize_900/sample_loading_grid9/qpos14", 419_856),
    ("mixer_operating", f"{_ROOT}/outputs/sim_finalize_900/mixer_operating_grid9/qpos14", 364_256),
    ("item_assembly", f"{_ROOT}/outputs/sim_finalize_900/item_assembly_grid9/qpos14", 494_591),
    ("drawer_open_place", f"{_ROOT}/outputs/sim_finalize_900/drawer_open_place_grid9/qpos14", 366_832),
    ("items_handover", f"{_ROOT}/outputs/sim_finalize_900/items_handover_grid9/qpos14", 318_693),
    ("water_pouring", f"{_ROOT}/outputs/sim_finalize_900/water_pouring_grid9/qpos14", 516_677),
)

config_dict = dict(
    name="sla_robosynchallenge_sim10",
    model=pi0_config.Pi0Config(pi05=True),
    data=MixedLeRobotDataConfig(
        assets=AssetsConfig(
            assets_dir="assets",
            asset_id="sla_robosynchallenge_sim10",
        ),
        use_eef_action=False,
        use_quantile_norm=True,
        fast_local_loading=True,
        sources=tuple(_source(*s) for s in _SIM10),
    ),
    state_dropout_prob=0.25,
    freeze_filter=pi0_config.Pi0Config(pi05=True).get_freeze_filter(),
    weight_loader=weight_loaders.CheckpointWeightLoader("checkpoints/SLA_base/params"),
    num_train_steps=30_000,
    save_interval=5_000,
    keep_period=5_000,
    batch_size=64,
    num_workers=8,
    fsdp_devices=1,
    ema_decay=0.999,
    # Below is Spatial Forcing configs
    align_enabled=True,
    align_target_model="auto",
    vggt_weight_path="checkpoints/omnivggt",
    vla_layers_align=12,
    vla_adapt_layers_align=False,
    vggt_layers_align=-1,
    vggt_adapt_layers_align=False,
    pooling_func="bilinear",
    use_vggt_pe=True,
    use_vlm_norm=True,
    align_loss_coeff=0.5,
    ignore_img_padding_area=True,
    # omnivggt configs
    use_camera_params=False,
    # align hard-device config
    align_device_mode="shared",
    align_vggt_devices=8,
    align_feature_batch_size=32,
)
my_config = TrainConfig(**config_dict)
