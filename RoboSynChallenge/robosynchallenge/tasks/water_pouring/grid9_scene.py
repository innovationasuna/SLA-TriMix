"""Water-only scene setup; geometry and mouth markers come from the scaled mesh."""
import json, os, glob
import numpy as np
import torch
from pathlib import Path


def select_bottle(env, rng):
    if not getattr(env,'_water_cfg',{}).get('expert',{}).get('bottle_library',True):return
    root=Path(__file__).resolve().parent/'bottles'
    if not (root/'bottles.json').exists():return
    if not hasattr(env,'_water_bottle_pool'):
        from .bottle_loader import load_bottle
        env._water_official_bottle=env.sim.get_rigid_object('bottle')
        env._water_bottle_entries=json.load(open(root/'bottles.json'))['bottles']
        env._water_bottle_pool={b['id']:load_bottle(env.sim,root,b,uid='water_'+b['id'],position=[10,0,-5],body_type='kinematic') for b in env._water_bottle_entries}
        env._water_library_unit_inertia={k:o.get_inertia().clone()/next(b['mass_kg'] for b in env._water_bottle_entries if b['id']==k) for k,o in env._water_bottle_pool.items()}
    for i,o in enumerate([env._water_official_bottle,*env._water_bottle_pool.values()]):
        o.set_body_type('kinematic');p=o.get_local_pose().clone();p[0]=torch.tensor([10+i,0,-5,1,0,0,0]);o.set_local_pose(p);o.clear_dynamics()
    entries=env._water_bottle_entries
    ecfg=getattr(env,'_water_cfg',{}).get('expert',{})
    choice=ecfg.get('bottle_id')
    # bottle_weights {id: weight}; default (user, 11-13): all bottles equally likely
    w=np.array([float((ecfg.get('bottle_weights') or {}).get(b['id'],1.)) for b in entries]);w/=w.sum()
    entry=next(b for b in entries if b['id']==choice) if choice else entries[int(rng.choice(len(entries),p=w))]
    obj=env._water_bottle_pool[entry['id']];obj.set_body_type('dynamic')
    env.sim._rigid_objects['bottle']=obj;env._water_bottle_entry=entry
    # The shared distractor functor caches by uid; 'bottle' aliases a new mesh each reset.
    for hook in getattr(env,'after_demo_plan_hooks',[]) or []:
        owner=getattr(hook,'__self__',None)
        if owner is not None and 'bottle' in getattr(owner,'_task_uids',[]):
            for cache_name in ('_local_cache','_hull_cache'):
                cache=getattr(owner,cache_name,{})
                for key in list(cache):
                    if key[0]=='bottle':cache.pop(key)



def geometry(env):
    import trimesh
    from embodichain.data.dataset import get_data_path
    entry=getattr(env,'_water_bottle_entry',None);key=entry['id'] if entry else 'official_scaled'
    if getattr(env,'_water_geometry_key',None)==key:return env._water_geometry
    # the cup as configured (the repaired scan assets/water_pouring_real/paper_cup.ply in grid9)
    try:
        cc=env.sim.get_rigid_object('cup').cfg;cup=(cc.shape.fpath,list(cc.body_scale),2)
    except Exception:
        cup=('assets/water_pouring_real/paper_cup.ply',[1.03,1.03,1.],2)
    specs={'cup':cup,'bottle':('assets/bottle/bottle.obj',[.14,.14,.14],1)}
    out={}
    for uid,(path,scale,axis) in specs.items():
        if uid=='bottle' and entry:
            root=Path(__file__).resolve().parent/'bottles'
            chunks=[np.asarray(trimesh.load(root/f,force='mesh').vertices) for f in entry['collision']['hulls']]
            v=np.concatenate(chunks);axis=2;scale=[1,1,1]
        else:
            path=path if os.path.isfile(path) else get_data_path(path)
            v=np.asarray(trimesh.load(path,force='mesh').vertices)*scale;chunks=[v]
        lo,hi=v.min(0),v.max(0);center=(lo+hi)/2;mouth=center.copy();mouth[axis]=hi[axis]
        if uid=='bottle' and entry:mouth=np.array(entry['mouth']['center_m'])
        out[uid]={'vertices':v,'collision_chunks':chunks,'lo':lo,'hi':hi,'center':center,'mouth':mouth,'axis':axis,'height':float(hi[axis]-lo[axis]),'scale':scale}
        axis_vector=np.eye(3)[axis]
        if uid=='cup':
            # The scanned cup's rim/base are tilted about 5.6 degrees in its local frame.
            # Measure the physical cup axis and rim, not the mesh coordinate z axis.
            from scipy.spatial import ConvexHull
            hull=ConvexHull(v);tri=v[hull.simplices]
            areas=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
            normals=hull.equations[:,:3];top=normals[:,2]>.95
            axis_vector=np.average(normals[top],axis=0,weights=areas[top]);axis_vector/=np.linalg.norm(axis_vector)
            out[uid]['mouth']=np.average(tri[top].mean(1),axis=0,weights=areas[top])
        out[uid]['axis_vector']=axis_vector
        if uid=='bottle' and entry:out[uid]['grip']=entry['grip']
    env._water_geometry=out;env._water_geometry_key=key
    return out


def place_water_grid9(env, env_ids, region_file):
    """Reset event: bottle of this episode, zero start with open grippers, cup and bottle in one cell of their equal-area
    grids (balanced over the ledgers of the run), masses and centres of mass."""
    reg=json.load(open(region_file))
    rng=getattr(env,'_water_scene_rng',None)
    if rng is None:
        rng=np.random.default_rng(env.cfg.seed); env._water_scene_rng=rng
    select_bottle(env,rng);geo=geometry(env)
    # Exactly zero, fully open, including the mimic finger; same API as table's verified start event.
    r=env.robot
    for side in ('left','right'):
        aids=r.get_joint_ids(side+'_arm',remove_mimic=True)
        q=torch.zeros((1,len(aids)),device=env.device)
        r.set_qpos(qpos=q,joint_ids=aids,target=False);r.set_qpos(qpos=q,joint_ids=aids)
        gids=r.get_joint_ids(side+'_eef'); lim=r.body_data.qpos_limits[0,gids]
        q=lim[:,1][None]
        r.set_qpos(qpos=q,joint_ids=gids,target=False);r.set_qpos(qpos=q,joint_ids=gids)
    cnt=np.zeros(9,int)
    ledger=os.environ.get('WATER_LEDGER')
    if ledger:
        for f in glob.glob(str(Path(ledger).parent/'*.jsonl')):
            for line in open(f):
                try:
                    a=json.loads(line)
                    if a.get('saved'):cnt[a['meta']['layout']['cell']]+=1
                except (ValueError,KeyError):pass
    cell=int(rng.choice(np.flatnonzero(cnt==cnt.min())))
    layout={'cell':cell,'bottle_id':env._water_geometry_key,'mass':{},'xy':{},'inertia':{}}
    from .grid9_region import sample_region
    # the cup stands to the left of the bottle (real: cup axis >= 13.4 cm further +y); the regions may overlap in x
    min_dy=float(getattr(env,'_water_cfg',{}).get('expert',{}).get('min_dy',.11))
    for _ in range(1000):
        pair={u:sample_region(reg[u],cell,rng) for u in ('cup','bottle')}
        if pair['cup'][1]-pair['bottle'][1]>=min_dy:break
    for uid,(low,high) in {'cup':(.01,.03),'bottle':(.03,.2)}.items():
        o=env.sim.get_rigid_object(uid)
        if uid=='cup' and 'cup_contact_offset' in getattr(env,'_water_cfg',{}).get('expert',{}):
            import copy
            attrs=copy.deepcopy(o.cfg.attrs);attrs.contact_offset=env._water_cfg['expert']['cup_contact_offset'];o.set_attrs(attrs,env_ids=env_ids)
        p=o.get_local_pose()[0:1].clone()
        xy=pair[uid]
        fixed_xy=getattr(env,'_water_cfg',{}).get('expert',{}).get('fixed_xy',{})
        if uid in fixed_xy:xy=np.asarray(fixed_xy[uid],dtype=float)
        # Explicitly restore upright; reset() does not restore a fallen object's rotation.
        if uid=='bottle' and not hasattr(env,'_water_bottle_entry'):
            p[0,3:7]=torch.tensor([2**-.5,2**-.5,0.,0.],device=p.device)
            R=np.array([[1.,0,0],[0,0,-1.],[0,1.,0]])
        else:
            p[0,3:7]=torch.tensor([1.,0.,0.,0.],device=p.device);R=np.eye(3)
        zmin=(geo[uid]['vertices']@R.T)[:,2].min()
        p[0,:3]=torch.tensor([*xy,.825-zmin+.001],device=p.device)
        o.set_local_pose(p,env_ids=env_ids); o.clear_dynamics(env_ids=env_ids)
        old_mass=o.get_mass().clone();old_inertia=o.get_inertia().clone()
        if not hasattr(env,'_water_unit_inertia'):env._water_unit_inertia={}
        if uid not in env._water_unit_inertia:
            # Both source objects are instantiated at 10 g in gym_config.json.
            env._water_unit_inertia[uid]=old_inertia/.01
        if uid=='bottle' and hasattr(env,'_water_bottle_entry'):
            env._water_unit_inertia[uid]=env._water_library_unit_inertia[env._water_bottle_entry['id']]
        mass=float(rng.uniform(low,high));o.set_mass(torch.tensor([mass]),env_ids=env_ids)
        o.set_inertia(env._water_unit_inertia[uid]*mass,env_ids=env_ids)
        layout['inertia'][uid]={'mass_before':old_mass.tolist(),'inertia_before':old_inertia.tolist(),'inertia_after_mass_change':o.get_inertia().tolist()}
        com=np.r_[geo[uid]['center'],1.,0.,0.,0.]
        o.set_com_pose(torch.tensor(com,dtype=torch.float32)[None],env_ids=env_ids)
        layout['mass'][uid]=mass;layout['xy'][uid]=xy.tolist()
    env.sim.update(step=30)
    env._water_layout=layout


def _solid_palette(env, lo, hi, n, seed=20261113):
    """n solid colour textures in the box [lo, hi] (hybrid renders a base-colour texture instead of the colour
    factor), cached in the sim texture cache."""
    key=f'__water_solid_{tuple(lo)}_{tuple(hi)}_{n}'
    cache=env.sim.get_texture_cache()
    if key in cache:return cache[key]
    cols=np.random.default_rng(seed).uniform(np.asarray(lo,float),np.asarray(hi,float),(n,3))
    dex=env.sim.get_env();out=[]
    for c in cols:
        a=np.full((2,2,4),255,dtype=np.uint8);a[...,:3]=np.round(c*255).astype(np.uint8)
        out.append(dex.create_color_texture(a,has_alpha=True))
    env.sim.set_texture_cache(key,out)
    return out


def _library(env, texture_path):
    """Texture objects of a texture folder, shared with randomize_visual_material (same cache key)."""
    key=f'{os.path.basename(texture_path)}__tex_objs'
    cache=env.sim.get_texture_cache()
    if key in cache:return cache[key]
    from embodichain.data import get_data_path
    from embodichain.utils.utility import read_all_folder_images
    dex=env.sim.get_env();out=[]
    for t in read_all_folder_images(get_data_path(texture_path)):
        t=np.asarray(t.cpu() if hasattr(t,'cpu') else t)
        if t.shape[2]==3:t=np.concatenate([t,np.full(t.shape[:2]+(1,),255,dtype=t.dtype)],2)
        out.append(dex.create_color_texture(t.astype(np.uint8),has_alpha=True))
    env.sim.set_texture_cache(key,out)
    return out


from embodichain.lab.gym.envs.managers import Functor  # noqa: E402


class randomize_water_bottle_looks(Functor):
    """Cap and label of the bottle in use (the body stays clear PET): with p_original the real-like look (the cap's
    own colour from bottles.json, the parts in clear_parts as clear PET too), otherwise a random look, each part a solid colour from base_color_range or (p_library of the
    random calls) a texture of texture_path. One choice per call for the whole bottle; the random material
    instances are created once per bottle part and re-attached afterwards."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._rand={}
        self._clear=None

    def __call__(self, env, env_ids, p_original=0.5, p_library=0.5, base_color_range=((0.2,0.2,0.2),(1.,1.,1.)),
                 texture_path='assets/background_texture/100', solid_texture_count=32, clear_parts=('label',),
                 clear_material=None, **_):
        clear_material=dict(clear_material or {'base_color':[0.92,0.96,1.,1.],'roughness':0.03,'metallic':0.,'ior':1.5,'material_type':'BSDF'})
        from embodichain.lab.sim.material import VisualMaterialCfg
        obj=env.sim.get_rigid_object('bottle')
        objs=getattr(obj,'_bottle_part_objs',None);insts=getattr(obj,'_bottle_part_insts',None)
        if not objs or not insts:return
        original=np.random.random()<p_original
        modes={}
        for (part,i),o in objs.items():
            if original and part in clear_parts:
                # real-like: the real label is narrow and high (hardly seen by the wrist cameras); the modelled band
                # would show as an opaque sleeve, so it takes the clear PET of the body
                if self._clear is None:
                    self._clear=env.sim.create_visual_material(VisualMaterialCfg.from_dict({'uid':'water_label_clear',**clear_material})).create_instance('water_label_clear_inst')
                o.set_material(self._clear.mat);modes[part]='clear';continue
            if original:
                o.set_material(insts[(part,i)].mat);modes[part]='original';continue
            key=(id(o),part,i)
            inst=self._rand.get(key)
            if inst is None:
                uid=f'water_{part}_{i}_{len(self._rand)}_random'
                mat=env.sim.create_visual_material(VisualMaterialCfg(uid=uid,base_color=[1.,1.,1.,1.],roughness=0.5,metallic=0.))
                inst=self._rand[key]=mat.create_instance(uid+'_inst')
            lib=_library(env,texture_path) if texture_path else []
            if lib and np.random.random()<p_library:
                inst.set_base_color_texture(texture_obj=lib[np.random.randint(len(lib))]);modes[part]='library'
            else:
                pal=_solid_palette(env,base_color_range[0],base_color_range[1],int(solid_texture_count))
                inst.set_base_color_texture(texture_obj=pal[np.random.randint(len(pal))]);modes[part]='solid'
            o.set_material(inst.mat)
        env._water_bottle_look=modes
