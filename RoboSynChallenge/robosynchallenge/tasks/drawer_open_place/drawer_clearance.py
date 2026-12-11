"""Per-step collision-mesh clearances for the drawer expert only."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
from robosynchallenge.tasks.click_bell.arm_clearance import ArmClearance, _sample_surface

class Hull:
    def __init__(self, mesh):
        h=mesh.convex_hull
        self.vertices=np.asarray(h.vertices);self.center=self.vertices.mean(0)
        self.radius=float(np.linalg.norm(self.vertices-self.center,axis=1).max())
        self.equations=ConvexHull(self.vertices).equations
        self.tree=cKDTree(_sample_surface(h,.0015))
        self.lo,self.hi=h.bounds
    def distance(self,P,cut=.12):
        out=np.full(len(P),cut);sel=np.linalg.norm(P-self.center,axis=1)<self.radius+cut
        if sel.any():
            Q=P[sel];d=np.minimum(self.tree.query(Q,distance_upper_bound=cut)[0],cut)
            box=((Q>=self.lo)&(Q<=self.hi)).all(1)
            if box.any():
                v=(Q[box]@self.equations[:,:3].T+self.equations[:,3]).max(1)
                d[np.flatnonzero(box)[v<=0]]=v[v<=0]
            out[sel]=d
        return out

class HullUnion:
    def __init__(self,meshes):
        hulls=[Hull(m) for m in meshes]
        import open3d as o3d
        import trimesh
        mesh=trimesh.util.concatenate([m.convex_hull for m in meshes])
        self.scene=o3d.t.geometry.RaycastingScene(nthreads=1)
        self.scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices,dtype=np.float32)),o3d.core.Tensor(np.asarray(mesh.faces,dtype=np.uint32)))
        self.o3d=o3d
        self.hulls=hulls
        vv=np.concatenate([h.vertices for h in hulls]);self.lo=vv.min(0);self.hi=vv.max(0)
    def distance(self,P,cut=.12):
        out=np.linalg.norm(np.maximum(np.maximum(self.lo-P,P-self.hi),0.),axis=1)
        # Far points use the mesh AABB lower bound; never cap link-centre distances
        # at a value smaller than the link radius (that would refine every frame).
        near=out<.08
        if not near.any():return out
        Q=P[near];d=np.minimum(self.scene.compute_distance(self.o3d.core.Tensor(np.asarray(Q,dtype=np.float32)),nthreads=1).numpy().astype(float),cut)
        for h in self.hulls:
            box=((Q>=h.lo)&(Q<=h.hi)).all(1)
            if box.any():
                v=(Q[box]@h.equations[:,:3].T+h.equations[:,3]).max(1)
                ii=np.flatnonzero(box)[v<=0];d[ii]=np.minimum(d[ii],v[v<=0])
        out[near]=d;return out

class DrawerClearance:
    """Robot (collision-mesh sample points, every step) against the cabinet parts and the tomato.
    Parts of the upper drawer's inner box: 'handle' (the official handle's three convex parts), 'drawer' (the rest of
    the inner box: the drawer the right hand pulls); everything else of both drawers is 'cabinet'."""

    def __init__(self, env):
        import trimesh
        from embodichain.data.dataset import get_data_path
        self.env = env; self.arm = ArmClearance(); self.cache = {}
        tomato_dir = Path(__file__).resolve().parents[3] / 'assets'
        # conservative envelope of the tomato's visual mesh (never shrunk) and its collision cylinder
        self.tomato = HullUnion([trimesh.load(tomato_dir / 'tomato/tomato_asset_simready/asset_simready.obj', force='mesh')])
        self.tomato_pts = np.concatenate([_sample_surface(trimesh.load(tomato_dir / f'drawer_grid9/{f}', force='mesh'), .003)
                                          for f in ('tomato_cylinder35_collision.obj', 'tomato_base_disc50x6.obj')])
        self._get = get_data_path

    def _links(self, uid):
        """link -> category -> HullUnion of the URDF that uid is built from now (cached per URDF: the upper drawer's
        URDF changes with the handle height)."""
        import trimesh
        art = self.env.sim.get_articulation(uid)
        key = (uid, str(art.cfg.fpath))
        if key in self.cache:
            return self.cache[key]
        path = Path(art.cfg.fpath)
        if not path.is_absolute():
            for base in (Path(__file__).resolve().parents[3], Path.cwd()):
                if (base / path).exists():
                    path = base / path; break
        if not path.exists():
            path = Path(self._get(str(art.cfg.fpath)))
        out = {}
        root = ET.parse(path).getroot()
        for link in root.findall('link'):
            ms = []
            for col in link.findall('collision'):
                shape = col.find('geometry'); mesh = shape.find('mesh'); box = shape.find('box')
                if mesh is not None:
                    fn = Path(mesh.get('filename')); fn = fn if fn.is_absolute() else path.parent / fn
                    m = trimesh.load(fn, force='mesh'); m.apply_scale([float(x) for x in mesh.get('scale', '1 1 1').split()])
                    parts = m.split(only_watertight=False)
                elif box is not None:
                    parts = [trimesh.creation.box([float(x) for x in box.get('size').split()])]
                else:
                    continue
                o = col.find('origin'); T = np.eye(4)
                if o is not None:
                    T[:3, :3] = Rotation.from_euler('xyz', [float(x) for x in o.get('rpy', '0 0 0').split()]).as_matrix()
                    T[:3, 3] = [float(x) for x in o.get('xyz', '0 0 0').split()]
                for m in parts:
                    m.apply_transform(T)
                    ms.append((col.get('name', ''), m.copy()))
            if ms:
                groups = {}
                for name, m in ms:
                    m.apply_scale([1, 1, .35])
                    if uid == 'drawer' and link.get('name') == 'inner_box':
                        cat = 'handle' if name.startswith('handle') else 'drawer'
                    else:
                        cat = 'cabinet'
                    groups.setdefault(cat, []).append(m)
                out[link.get('name')] = {}
                for cat, mm in groups.items():
                    union = HullUnion(mm); union.label = f'{uid}/{link.get("name")}/{cat}'
                    out[link.get('name')][cat] = union
        self.cache[key] = out
        return out

    def check(self, A, meta, cfg, stride=1):
        """Every step (stride 1), or every stride-th step as a quick pre-check."""
        e = self.env; C = self.arm; N = len(A); B = meta['bounds']; tz = cfg['table_z']; lay = meta['layout']
        ALL = range(0, N, stride)
        scale = lay.get('cabinet_scale', 1.)
        # Contact keeps the real fingers from reaching the closed command: check the envelope of the held objects.
        safe = A.copy()
        for s, gi, width in [('left', 6, cfg['tomato_hold_width']), ('right', 13, cfg['handle_hold_width'])]:
            a, b = B[s]['close'][0], B[s]['open'][1]
            safe[a:b, gi] = np.maximum(safe[a:b, gi], width / .1)
        poses = C.poses(safe)
        phase = {s: np.array(['end'] * N, dtype=object) for s in B}
        for s in B:
            for name, (a, b) in B[s].items():
                phase[s][a:b] = name
        draw = np.zeros(N); dq = np.asarray(meta['drawer_q'], dtype=float); draw[:min(N, len(dq))] = dq[:N]
        draw[len(dq):] = dq[-1] if len(dq) else 0.
        root = e.sim.get_articulation('drawer').get_link_pose('outer_box', to_matrix=True)[0].cpu().numpy(); axis = root[:3, 0]
        flinks_r = ['right_link7', 'right_link8']
        groups = {'cabinet': [], 'handle': [], 'drawer': []}
        for uid in ('drawer', 'drawer_background'):
            links = self._links(uid)
            art = e.sim.get_articulation(uid)
            for link, categories in links.items():
                T = art.get_link_pose(link, to_matrix=True)[0].cpu().numpy()
                for cat, union in categories.items():
                    groups[cat].append((union, T, uid == 'drawer' and link == 'inner_box'))

        def distance(P, k, group):
            d = np.full(len(P), 9.)
            for g in (group if isinstance(group, (list, tuple)) else [group]):
                for union, T, moving in groups[g]:
                    shift = axis * draw[k] if moving else 0.
                    Q = (P - T[:3, 3] - shift) @ T[:3, :3] / scale
                    d = np.minimum(d, union.distance(Q, cut=.12 / scale) * scale)
            return d
        obj = e.sim.get_articulation('duck').get_local_pose(to_matrix=True)[0].cpu().numpy()
        tomato_poses = np.repeat(obj[None], N, axis=0)
        kc = B['left']['close'][1] - 1; ko = B['left']['open'][0]
        offset = np.linalg.inv(poses['left_link6'][kc]) @ obj
        tomato_poses[kc:ko + 1] = poses['left_link6'][kc:ko + 1] @ offset
        tomato_poses[ko + 1:] = tomato_poses[ko]
        ts = lay.get('tomato_scale', .9)

        def tomato_distance(P, k):
            M = tomato_poses[k]
            return self.tomato.distance((P - M[:3, 3]) @ M[:3, :3] / ts) * ts
        ko_r = B['right']['open'][0]
        k_clear = N
        for k in range(ko_r, N):
            if float(distance(C.world(poses, flinks_r, k), k, ['drawer', 'handle']).min()) >= .03:
                k_clear = k; break
        for k in range(B['right']['open'][1], N):     # after the opening: target until 3 cm away, then retreat
            if k < k_clear:
                phase['right'][k] = 'lift_off'
            elif phase['right'][k] == 'lift_off':
                phase['right'][k] = 'retreat'
        res = {'right_clear_step': {'min_m': float(k_clear), 'step': int(k_clear), 'threshold_m': None}}; fail = []

        def where(P, k):
            """Nearest obstacle part to the point P (3,) at step k and P in the upper drawer's root frame (unscaled)."""
            best = None
            for g in groups:
                for union, T, moving in groups[g]:
                    shift = axis * draw[k] if moving else 0.
                    dd = float(union.distance(((P[None] - T[:3, 3] - shift) @ T[:3, :3]) / scale, cut=.12 / scale)[0] * scale)
                    if best is None or dd < best[0]:
                        best = (dd, union.label)
            loc = ((P - root[:3, 3]) @ root[:3, :3]) / scale / np.array([1, 1, .35])
            return {'obstacle': best[1] if best else None, 'point_root_local': loc.round(4).tolist()}

        def put(name, ret, thr, links=None, fn=None):
            d, k = ret; res[name] = {'min_m': float(d), 'step': int(k), 'threshold_m': thr,
                                     'phase': {s_: str(phase[s_][k]) for s_ in phase} if 0 <= k < N else None}
            if (d < thr or cfg.get('clearance_where')) and links and fn is not None and 0 <= k < N:   # which link, where
                per = {n: float(fn(C.world(poses, [n], k), k).min()) for n in links}
                n = min(per, key=per.get)
                P = C.world(poses, [n], k); i = int(np.argmin(fn(P, k)))
                res[name].update(link=n, link_min=round(per[n], 4), point=P[i].round(4).tolist(), **where(P[i], k))
            if d < thr:
                fail.append(name)
        put('arm_arm', C.arm_arm(poses, ALL, thr=.053), .053)
        nf = ['link2', 'link3', 'link4', 'link5', 'link6', 'gripper_base']; f = ['link7', 'link8']
        near = {'descend', 'close', 'hold', 'pull', 'open', 'lift_off', 'transfer', 'settle'}
        for s in ['left', 'right']:
            nlinks = [f'{s}_{x}' for x in nf]; flinks = [f'{s}_{x}' for x in f]; alllinks = [f'{s}_{x}' for x in ['link1'] + nf + f]
            ids_near = [k for k in ALL if phase[s][k] in near]
            ids_air = [k for k in ALL if phase[s][k] not in near]
            # Fingers may touch their own target (the tomato for the left); every other part keeps its tier.
            if s == 'left':
                put('left_tomato', C.min_over(poses, ALL, nlinks, tomato_distance, .015), .015)
            else:
                put('right_tomato', C.min_over(poses, ALL, alllinks, tomato_distance, .03), .03)
            put(s + '_table_body', C.min_over(poses, ALL, nlinks, lambda P, k: P[:, 2] - tz, .05), .05)
            for label, ids, thr in [('air', ids_air, .03), ('near', ids_near, 0.)]:
                if ids:
                    put(s + '_table_finger_' + label, C.min_over(poses, ids, flinks, lambda P, k: P[:, 2] - tz, thr), thr)
            put(s + '_base_body', C.arm_body(poses, s, ALL, nf[1:], .05), .05)
            put(s + '_base_fingers', C.arm_body(poses, s, ALL, f, .03), .03)
            arm_links = [f'{s}_link{i}' for i in range(1, 7)]
            put(s + '_cabinet_arm', C.min_over(poses, ALL, arm_links, lambda P, k: distance(P, k, ['cabinet', 'drawer']), .03), .03)
            fn = lambda P, k: distance(P, k, 'cabinet')
            if s == 'right':     # the handle sits in front of the cabinet's top edge: fingers on their own threshold
                hold_r = [k for k in ids_near if phase[s][k] in {'descend', 'close', 'hold', 'pull', 'open', 'lift_off'}]
                thr_f = cfg.get('right_finger_cabinet_min', .015)
                if hold_r:
                    put('right_cabinet_fingers_handle', C.min_over(poses, hold_r, flinks, fn, thr_f), thr_f, flinks, fn)
                    tb = cfg.get('right_body_handle_min', .015)
                    put('right_cabinet_body_handle', C.min_over(poses, hold_r, nlinks[:-1], fn, tb), tb, nlinks[:-1], fn)
                    # the gripper base passes just over the cabinet top's front edge in the real grasp (exception)
                    tg = cfg.get('right_gripper_base_cabinet_min', .015)
                    put('right_cabinet_gripper_base_handle', C.min_over(poses, hold_r, nlinks[-1:], fn, tg), tg, nlinks[-1:], fn)
                ids_near = [k for k in ids_near if k not in set(hold_r)]
            for label, ids, thr in [('air', ids_air, .03), ('near', ids_near, .015)]:
                if ids:
                    put(s + '_cabinet_' + label, C.min_over(poses, ids, alllinks, fn, thr), thr, alllinks, fn)
            if s == 'left':
                for label, ids, thr in [('air', ids_air, .03), ('near', ids_near, .015)]:
                    if ids:
                        fn = lambda P, k: distance(P, k, 'drawer')
                        put('left_drawer_' + label, C.min_over(poses, ids, alllinks, fn, thr), thr, alllinks, fn)
                put('left_handle', C.min_over(poses, ALL, alllinks, lambda P, k: distance(P, k, 'handle'), .015), .015)
            else:
                # The pulled drawer is the right hand's target: from the descent to the lift-off its fingers only
                # must not touch it (the back finger sits between the beam and the panel); other parts keep C / B.
                hold = [k for k in ALL if phase[s][k] in {'descend', 'close', 'hold', 'pull', 'open', 'lift_off'}]
                rest = [k for k in ALL if k not in set(hold)]
                if hold:
                    fd = lambda P, k: distance(P, k, 'drawer')
                    put('right_drawer_fingers_target', C.min_over(poses, hold, flinks, fd, cfg['right_finger_drawer_min']),
                        cfg['right_finger_drawer_min'], flinks, fd)
                    tb = cfg.get('right_body_handle_min', .015)
                    fdb = lambda P, k: distance(P, k, 'drawer')
                    put('right_drawer_body_target', C.min_over(poses, hold, nlinks[:-1], fdb, tb), tb, nlinks[:-1], fdb)
                    # the gripper base passes just over the panel top behind the cabinet's front edge (same exception)
                    tg = cfg.get('right_gripper_base_cabinet_min', .015)
                    put('right_drawer_gripper_base_target', C.min_over(poses, hold, nlinks[-1:], fdb, tg), tg, nlinks[-1:], fdb)
                if rest:
                    fn = lambda P, k: distance(P, k, 'drawer')
                    put('right_drawer_rest', C.min_over(poses, rest, alllinks, fn, .03), .03, alllinks, fn)
                put('right_handle_body', C.min_over(poses, ALL, nlinks, lambda P, k: distance(P, k, 'handle'), .015), .015)
                # The handle remains the current target until the fingertips have withdrawn (lift-off done).
                ids = [k for k in ALL if phase[s][k] in {'retreat', 'end'}]
                if ids:
                    put('right_handle_fingers_air', C.min_over(poses, ids, flinks, lambda P, k: distance(P, k, 'handle'), .03), .03)
        # The carried tomato (collision cylinder) against the cabinet, the drawer and the handle until it is let go.
        best = (9., -1)
        lo = B['left']['hold'][1]
        for k in range(lo, ko + 1, stride):
            M = tomato_poses[k]
            Pv = (self.tomato_pts * ts) @ M[:3, :3].T + M[:3, 3]
            dd = float(distance(Pv, k, ['cabinet', 'drawer', 'handle']).min())
            if dd < best[0]:
                best = (dd, k)
        put('held_tomato_cabinet', best, cfg['held_tomato_clear'])
        # visual envelope at the release (measured only: a soft tomato may brush the opening)
        Mv = tomato_poses[ko]
        Pv = (np.concatenate([h.vertices for h in self.tomato.hulls]) * ts) @ Mv[:3, :3].T + Mv[:3, 3]
        res['release_tomato_visual_to_drawer'] = {'min_m': float(distance(Pv, ko, ['cabinet', 'drawer', 'handle']).min()), 'step': int(ko), 'threshold_m': None}
        return {'min': res, 'fail': fail, 'every_step': True, 'mesh_sampling_m': {'finger': .0025, 'gripper_base': .0035, 'arm': .005, 'obstacle': 0.0},
                'arm_threshold_includes_sampling_margin': .003}
