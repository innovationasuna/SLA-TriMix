"""Water-only adaptation of the verified library placer: every-step swept volume."""
import numpy as np
from robosynchallenge.managers.events import place_distractors_for_task
from .grid9_scene import geometry


class place_water_distractors(place_distractors_for_task):
    def _local_points(self, asset, uid, link):
        if uid in ('cup','bottle') and link is None:
            # Includes cap collision geometry, and follows the currently selected bottle.
            return self._surface(geometry(self._env)[uid]['vertices'],.008,1000)
        return super()._local_points(asset,uid,link)

    def _plan_sweep(self, env, action_list):
        from .grid9_clearance import WaterClearance
        ex=env._water_expert
        checker=getattr(ex,'_water_clr',None) or WaterClearance(env)
        C=checker.arm;meta=env._water_meta;B=meta['bounds'];g=geometry(env)
        A=action_list.cpu().numpy().reshape(len(action_list),-1).copy()
        for s,col,width in [('left',6,.69),('right',13,g['bottle'].get('grip',{}).get('outer_diameter_m',.056)/.1)]:
            lo,hi=B[s]['close'][0],B[s]['open'][1];A[lo:hi,col]=np.maximum(A[lo:hi,col],width)
        P=C.poses(A);points=[];n=len(A);flip=np.diag([-1.,-1.,1.])
        for uid,Ts in P.items():
            if not uid.startswith(('left_','right_')) or uid not in C.pts['dense']:continue
            local=C.pts['dense'][uid]
            # The 5 cm placement margin exceeds the 3 cm B tier; keep dense points
            # on grasping parts, and at least 500 surface samples on other links.
            if len(local)>1000:local=local[::max(1,len(local)//1000)]
            world=local[None]@Ts[:,:3,:3].transpose(0,2,1)+Ts[:,None,:3,3]
            world=world.reshape(-1,3);points.append(world[world[:,2]<1.175])
        for side,uid in [('left','cup'),('right','bottle')]:
            initial=np.asarray(meta['initial'][uid]);Ts=np.repeat(initial[None],n,axis=0)
            relative=np.linalg.inv(np.asarray(meta['grasp'][side]))@initial
            lo,hi=B[side]['close'][1],B[side]['open'][0]
            for k in range(lo,hi):
                M=P[side+'_link6'][k];tcp=M.copy();tcp[:3,3]+=.143*M[:3,2];tcp[:3,:3]=M[:3,:3]@flip;Ts[k]=tcp@relative
            if hi>lo:Ts[hi:]=Ts[hi-1]
            local=self._surface(g[uid]['vertices'],.008,1000)
            world=(local[None]@Ts[:,:3,:3].transpose(0,2,1)+Ts[:,None,:3,3]).reshape(-1,3)
            points.append(world[world[:,2]<1.175])
        self.last_carried=['cup','bottle'];meta['distractor_sweep']={'steps':n,'stride':1,'clear_path_m':self.cfg.params.get('clear_path',.05)} if hasattr(self,'cfg') else {'steps':n,'stride':1,'clear_path_m':.05}
        return np.concatenate(points)
