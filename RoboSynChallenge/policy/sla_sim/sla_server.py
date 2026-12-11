"""SLA policy server for simulation evaluation (runs in the SLA venv, from <SLA policy dir>).

The simulator side (policy/sla_sim/deploy_policy.py, pi0.5 venv) cannot import SLA's openpi (both
packages are named openpi), so the trained SLA checkpoint is served over openpi's websocket protocol on
127.0.0.1 and the eval adapter is a client. Normalization statistics come from the checkpoint's own
assets/<asset id>/norm_stats.json (the asset id is whatever the run trained with, e.g. merged
simreal/... statistics), the same way serve_sla.py on the real robot and pi_model.py for pi0.5 do.

Usage (from the SLA policy dir, SLA venv):
  python sla_server.py --ckpt <checkpoint step dir> --port 8600 [--config sla_base_robosynchallenge_full]
Inputs per request: images/{cam_high, cam_left_wrist, cam_right_wrist} (uint8 HWC), joint_state (14), prompt.
Output: actions (50, 14), absolute joint targets.
"""
import argparse
import dataclasses
import glob
import json
import logging
import os
import time


def asset_id_of(ckpt_dir):
    hits = glob.glob(f"{ckpt_dir}/assets/**/norm_stats.json", recursive=True)
    if len(hits) != 1:
        raise SystemExit(f"expected one norm_stats.json under {ckpt_dir}/assets, found {hits}")
    return os.path.relpath(os.path.dirname(hits[0]), f"{ckpt_dir}/assets")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--config", default=None,
                    help="training config; default: 'name' in <ckpt>/effective_config.json, else sla_base_robosynchallenge_full")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from openpi.policies import policy_config as _policy_config
    from openpi.serving import websocket_policy_server
    from openpi.training import config as _config

    ckpt = os.path.abspath(a.ckpt)
    aid = asset_id_of(ckpt)
    name = a.config
    if name is None:
        rec = os.path.join(ckpt, "effective_config.json")
        name = json.load(open(rec))["name"] if os.path.isfile(rec) else "sla_base_robosynchallenge_full"
    logging.info("config %s", name)
    cfg = _config.get_config(name)
    # statistics live in <ckpt>/assets/<aid>/: point both repo_id and asset_id at it
    data = dataclasses.replace(cfg.data, repo_id=aid, assets=dataclasses.replace(cfg.data.assets, asset_id=aid))
    cfg = dataclasses.replace(cfg, data=data)
    t = time.time()
    policy = _policy_config.create_trained_policy(cfg, ckpt)
    logging.info("SLA checkpoint %s (norm stats %s) loaded in %.1f s", ckpt, aid, time.time() - t)
    server = websocket_policy_server.WebsocketPolicyServer(policy=policy, host="127.0.0.1", port=a.port,
                                                          metadata=policy.metadata)
    logging.info("SLA_SERVER_READY port %d", a.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
