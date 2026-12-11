"""Bottle of the water bottle library: one dynamic rigid body (the body with its explicit convex hulls) and the cap and
label as render-only children with their own materials (fast-rt paints all segments of one render body with the last
material, so the parts are separate render nodes). The material instance of each part is kept in
bottle._bottle_part_insts[(part, arena)] so that the look randomization can re-attach it."""
from pathlib import Path

from embodichain.lab.sim.cfg import RigidBodyAttributesCfg, RigidObjectCfg
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.objects import RigidObject
from embodichain.lab.sim.shapes import MeshCfg


def load_bottle(sim, root, entry, uid="bottle", position=(0, 0, 0), body_type="dynamic"):
    root = Path(root)
    c = entry["collision"]
    attrs = RigidBodyAttributesCfg(mass=entry["mass_kg"], rest_offset=c["rest_offset_m"], contact_offset=c["contact_offset_m"],
                                   static_friction=c["static_friction"], dynamic_friction=c["dynamic_friction"],
                                   min_position_iters=32, min_velocity_iters=8)
    cfg = RigidObjectCfg(uid=uid, shape=MeshCfg(fpath=str(root / entry["visual_parts_glb"]["body"])), attrs=attrs,
                         init_pos=position, body_type=body_type)
    envs = sim._arenas if sim._arenas else [sim._env]
    entities, children, insts = [], [], {}
    for i, env in enumerate(envs):
        parent = None
        for part in ["body", "cap", "label"]:
            obj = env.load_actor(str(root / entry["visual_parts_glb"][part]), duplicate=True, attach_scene=True)
            obj.set_name(f"{uid}_{part}_{i}")
            assert obj.get_render_body().get_mesh_count() == 1
            params = dict(entry["materials"][part])
            params["uid"] = f"{uid}_{part}_{i}"
            if params.get("base_color_texture"):
                params["base_color_texture"] = str(root / params["base_color_texture"])
            mat = sim.create_visual_material(VisualMaterialCfg.from_dict(params))
            inst = mat.create_instance(params["uid"] + "_inst")
            obj.set_material(inst.mat)
            insts[(part, i)] = inst
            if part == "body":
                count = obj.add_acd_rigidbody(cfg.to_dexsim_body_type(), str(root / c["compound_obj"]))
                assert obj.has_physical_shape() and count == c["recommended_convex_hull_count"]
                parent = obj
                entities.append(parent)
            else:
                obj.set_parent(parent)
                children.append(obj)
                assert not obj.has_physical_shape()
    bottle = RigidObject(cfg=cfg, entities=entities, device=sim.device)
    bottle._bottle_visual_children = children
    bottle._bottle_part_insts = insts
    bottle._bottle_part_objs = {(f"{p}", i): o for i in range(len(envs)) for p, o in zip(("cap", "label"), children[2 * i:2 * i + 2])}
    sim._rigid_objects[uid] = bottle
    return bottle
