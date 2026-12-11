"""Projected convex silhouette under the actual randomized top camera."""
import numpy as np
from scipy.spatial import ConvexHull
from .grid9_scene import geometry


def clip(poly, axis, value, less):
    out=[]
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        ia=(a[axis]<=value) if less else (a[axis]>=value)
        ib=(b[axis]<=value) if less else (b[axis]>=value)
        if ia:out.append(a)
        if ia!=ib:
            t=(value-a[axis])/(b[axis]-a[axis]);out.append(a+t*(b-a))
    return np.asarray(out).reshape(-1,2)


def area(poly):
    if len(poly)<3:return 0.
    return float(abs(np.sum(poly[:,0]*np.roll(poly[:,1],-1)-poly[:,1]*np.roll(poly[:,0],-1)))/2)


def measure(env):
    cam=env.sim.get_sensor('cam_high');T=cam.get_arena_pose(to_matrix=True)[0].cpu().numpy().astype(float);K=cam.get_intrinsics()[0].cpu().numpy().astype(float)
    # DexSim camera poses use a Y-up convention; distinguish forward/backward Z
    # against the centre of this camera's table view, not against the sampled object.
    zsign=1. if ((np.array([.6,0,.825])-T[:3,3])@T[:3,:3])[2]>0 else -1.
    result={'pose':T.tolist(),'intrinsics':K.tolist(),'forward_z_sign':zsign,'objects':{}}
    for uid,g in geometry(env).items():
        O=env.sim.get_rigid_object(uid).get_local_pose(to_matrix=True)[0].cpu().numpy()
        world=g['vertices']@O[:3,:3].T+O[:3,3];P=(world-T[:3,3])@T[:3,:3];depth=zsign*P[:,2]
        if np.any(depth<=0):result['objects'][uid]={'visible_fraction':0.};continue
        uv=np.c_[K[0,0]*P[:,0]/depth+K[0,2],-K[1,1]*P[:,1]/depth+K[1,2]]
        hull=uv[ConvexHull(uv).vertices];a=area(hull);part=hull
        for axis,value,less in [(0,0,False),(0,639,True),(1,0,False),(1,479,True)]:
            if len(part):part=clip(part,axis,value,less)
        result['objects'][uid]={'visible_fraction':min(1.,area(part)/a),'pixel_min':uv.min(0).tolist(),'pixel_max':uv.max(0).tolist()}
    return result
