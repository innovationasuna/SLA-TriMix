"""Drawer-only support for the free single-link tomato URDF (visual mesh + separate collision shape)."""
from contextlib import contextmanager

from embodichain.lab.sim.objects.articulation import Articulation


@contextmanager
def tomato_urdf_initialization():
    # The installed DexSim rejects set_drive with no joints. Skip only the
    # tomato's empty drive initialization; preserve all other articulation work.
    original = Articulation._set_default_joint_drive

    def initialize(self):
        if self.cfg.uid == 'duck' and self.dof == 0:
            return
        return original(self)
    Articulation._set_default_joint_drive = initialize
    try:
        yield
    finally:
        Articulation._set_default_joint_drive = original


def _rebind(functor, old, obj, env):
    if getattr(functor, 'entity', None) is not old:
        return
    functor.entity = obj
    if getattr(functor, '_new_mode', False):
        functor._init_reuse(env)
    elif hasattr(functor, '_legacy_mat'):
        obj.set_visual_material(functor._legacy_mat, link_names=functor.entity_cfg.link_names)


def recreate_drawer(env, fpath):
    """The upper drawer rebuilt from another URDF (handle height variant), same config otherwise; the material functors
    bound to it are rebound as for the tomato."""
    from copy import deepcopy
    old = env.sim.get_articulation('drawer')
    cfg = deepcopy(old.cfg)
    cfg.fpath = fpath
    if not env.sim.remove_asset('drawer'):
        raise RuntimeError('Cannot remove the drawer during reset')
    obj = env.sim.add_articulation(cfg)
    for mode_cfgs in env.event_manager._mode_functor_cfgs.values():
        for term in mode_cfgs:
            functor = term.func
            _rebind(functor, old, obj, env)
            for inner, _ in getattr(functor, '_inner', []):
                _rebind(inner, old, obj, env)
    return obj


def recreate_tomato(env):
    """Reset the free root without changing its dynamic/static classification.

    Robot, drawer, camera, distractor pool and recorder remain alive. Material
    functors cache the entity and material instances, so rebind both explicitly
    (also the per-mode inner functors of randomize_visual_material_modes).
    The installed CPU articulation keeps its root velocity through clear_dynamics,
    hence the rebuild instead of a pose reset.
    """
    from copy import deepcopy
    old = env.sim.get_articulation('duck')
    cfg = deepcopy(old.cfg)
    if not env.sim.remove_asset('duck'):
        raise RuntimeError('Cannot remove drawer tomato during reset')
    with tomato_urdf_initialization():
        obj = env.sim.add_articulation(cfg)
    for mode_cfgs in env.event_manager._mode_functor_cfgs.values():
        for term in mode_cfgs:
            functor = term.func
            _rebind(functor, old, obj, env)
            for inner, _ in getattr(functor, '_inner', []):
                _rebind(inner, old, obj, env)
    return obj
