"""Every-step mesh-surface clearance, including carried objects and release grace."""
import numpy as np
import time
from robosynchallenge.tasks.click_bell.arm_clearance import ArmClearance,ConvexBody,ARM_LINKS,FINGERS
from .grid9_scene import geometry


class CollisionUnion:
    """Signed queries against the same explicit convex pieces as the bottle physics."""
    def __init__(self, chunks):
        from scipy.spatial import cKDTree,Delaunay,ConvexHull
        self.solids=[Delaunay(v[ConvexHull(v).vertices]) for v in chunks]
        self.parts=[ConvexBody(v) for v in chunks]
        self.surf=np.concatenate([b.surf for b in self.parts])
        self.tree=cKDTree(self.surf)

    def dist(self,P,cutoff=.3):
        P=np.asarray(P)
        d=np.minimum(self.tree.query(P,distance_upper_bound=cutoff)[0],cutoff)
        for b,solid in zip(self.parts,self.solids):
            ix=np.flatnonzero(np.all((P>=b.lo)&(P<=b.hi),axis=1))
            if not len(ix):continue
            ix=ix[solid.find_simplex(P[ix],tol=1e-10)>=0]
            if not len(ix):continue
            # 3D plane dot products do not benefit from spawning a BLAS team.
            v=(np.einsum('ij,kj->ik',P[ix],b.A,optimize=False)+b.b).max(1)
            inside=v<=0
            d[ix[inside]]=np.minimum(d[ix[inside]],v[inside])
        return d


class WaterArmClearance(ArmClearance):
    """Same dense surface queries, with rigid-distance invariance avoiding tree rebuilds."""
    def arm_arm(self, poses, steps, thr=.05):
        from scipy.spatial import cKDTree
        if not hasattr(self, '_local_trees'):
            self._local_trees={n:cKDTree(p) for n,p in self.pts['dense'].items()}
        best,at=9.,-1
        left=['left_'+n for n in ARM_LINKS];right=['right_'+n for n in ARM_LINKS]
        rl=np.array([self.sph[n][1] for n in left]);rr=np.array([self.sph[n][1] for n in right])
        for k in steps:
            lc=np.stack([self.centre(poses,n,k) for n in left]);rc=np.stack([self.centre(poses,n,k) for n in right])
            lb=np.linalg.norm(lc[:,None]-rc[None],axis=2)-rl[:,None]-rr[None]
            ii,jj=np.nonzero(lb<min(thr+self.refine if thr>-1 else .10,best))
            if len(ii):
                d=9.
                for i in np.unique(ii):
                    T=poses[left[i]][k];P=self.world(poses,[right[j] for j in jj[ii==i]],k)
                    # FK matrices are orthonormal to float32 precision; this rigid
                    # inverse preserves distances within that numerical tolerance.
                    local=(P-T[:3,3])@T[:3,:3]
                    d=min(d,float(self._local_trees[left[i]].query(local)[0].min()))
            else:d=float(lb.min())
            if d<best:best,at=d,k
        return best,at


class WaterClearance:
    def __init__(self,env):
        self.env=env
        if not isinstance(getattr(env,'_water_arm_clearance',None),WaterArmClearance):env._water_arm_clearance=WaterArmClearance()
        self.arm=env._water_arm_clearance;g=geometry(env);self.geometry_key=env._water_geometry_key
        self.bodies={u:CollisionUnion(v['collision_chunks']) for u,v in g.items()}

    def check(self,states,meta,initial,observed=None,arm_threshold=.05):
        started=time.monotonic();last_query=started
        C=self.arm;N=len(states);g=geometry(self.env);a=np.asarray(states).copy();B=meta['bounds']
        if observed is None:
            for s,col,width in [('left',6,.69),('right',13,g['bottle'].get('grip',{}).get('outer_diameter_m',.056)/.1)]:
                lo,hi=B[s]['close'][0],B[s]['open'][1];a[lo:hi,col]=np.maximum(a[lo:hi,col],width)
        poses=C.poses(a);obj={};flip=np.diag([-1.,-1.,1.]);res={};fail=[]
        for s,u in [('left','cup'),('right','bottle')]:
            if observed is not None:obj[u]=np.asarray(observed[u]);continue
            ts=np.repeat(initial[u][None],N,axis=0);Tg=np.asarray(meta['grasp'][s]);rel=np.linalg.inv(Tg)@initial[u]
            c0,o0=B[s]['close'][1],B[s]['open'][0]
            for k in range(c0,o0):
                M=poses[s+'_link6'][k];tcp=M.copy();tcp[:3,3]+=.143*M[:3,2];tcp[:3,:3]=M[:3,:3]@flip;ts[k]=tcp@rel
            if o0>c0:ts[o0:]=ts[o0-1]   # released where the hand set it down (the replay moves it like the demo)
            obj[u]=ts
        def phase(s,k):
            for p,(lo,hi) in B[s].items():
                if lo<=k<hi:return p
            return 'end'
        # Lift begins in C, changing to B once the fingers actually clear the table.
        near={'near','close','hold','wait_lift','lift','place','settle','open','release_hold','retreat'}
        # planning margins (m) on chosen checks: the executed pose differs a little (in-hand slip, tracking)
        pm=(self.env._water_cfg['expert'].get('plan_margin') or {}) if observed is None else {}
        def put(name,v,thr):
            nonlocal last_query
            thr=thr+float(pm.get(name,0.))
            now=time.monotonic()
            last_query=now
            d,k=v;res[name]={'m':float(d),'step':int(k),'threshold_m':float(thr)}
            if d<thr:fail.append(name)
        # pour window (meta pour_window, else the bottle past 45 deg +- pad steps). With pour_tier {other_m, bottle_cup_m} the
        # hands' distance to the other object and bottle vs cup count as an operation there (C tier); without it the
        # B tier holds everywhere and the window's minima are only recorded (info_*). pour_tier.arm_m (optional): the
        # two arms' threshold inside the window (else arm_threshold everywhere)
        pt=self.env._water_cfg['expert'].get('pour_tier')
        pad=int((pt or {}).get('pad',10))
        pw=meta.get('pour_window') or [max(0,B['right'].get('pour',[0,0])[0]-pad),min(N,B['right'].get('upright',[0,0])[1]+pad)]
        W=set(range(max(0,int(pw[0])),min(N,int(pw[1]))))
        arm_w=(pt or {}).get('arm_m')
        if arm_w is None:
            put('arm_arm',C.arm_arm(poses,range(N),arm_threshold),arm_threshold)
        else:
            put('arm_arm',C.arm_arm(poses,[k for k in range(N) if k not in W],arm_threshold),arm_threshold)
            if not fail:put('arm_arm_pour',C.arm_arm(poses,sorted(W),float(arm_w)),float(arm_w))
        if fail:return {'min':res,'fail':fail}
        def opstep(s,k):return phase(s,k) in near or (pt is not None and k in W)
        for s,u,other in [('left','cup','bottle'),('right','bottle','cup')]:
            full=[s+'_'+n for n in ARM_LINKS]
            nf=[s+'_'+n for n in ('link2','link3','link4','link5','link6','gripper_base')]
            fingers=[s+'_'+n for n in FINGERS]
            put(s+'_table_nonfinger',C.min_over(poses,range(N),nf,lambda P,k:P[:,2]-.825,.05),.05)
            for tier,thr in [('air',.03),('operation',0.)]:
                st=[k for k in range(N) if (phase(s,k) not in near)==(tier=='air')]
                if st:put(s+'_table_finger_'+tier,C.min_over(poses,st,fingers,lambda P,k:P[:,2]-.825,thr),thr)
            put(s+'_base_nonfinger',C.arm_body(poses,s,range(N),('link3','link4','link5','link6','gripper_base'),.05),.05)
            put(s+'_base_finger',C.arm_body(poses,s,range(N),FINGERS,.03),.03)
            def distance(uid,P,k):
                T=obj[uid][k];return self.bodies[uid].dist((P-T[:3,3])@T[:3,:3])
            for tier,thr in [('air',.03),('operation',float((pt or {}).get('other_m',.015)))]:
                st=[k for k in range(N) if (not opstep(s,k))==(tier=='air')]
                if st:put(s+'_other_'+tier,C.min_over(poses,st,full,lambda P,k:distance(other,P,k),thr),thr)
            if W:
                d_,k_=C.min_over(poses,sorted(W),full,lambda P,k:distance(other,P,k),.03)
                res['info_'+s+'_other_pourwin']={'m':float(d_),'step':int(k_)}
            # Open fingers must not sweep through the target before closing.
            st=list(range(B[s]['close'][0]))
            if st:put(s+'_pregrasp_finger',C.min_over(poses,st,fingers,lambda P,k:distance(u,P,k),0.),0.)
            # Only fingers may touch their current target. Nonfinger links must remain disjoint.
            if observed is None:
                # In the attached-object model, link6 and gripper_base have an exactly
                # constant transform to the target. Reuse that one distance for every held step.
                c0,o0=B[s]['close'][1],B[s]['open'][0]
                vals=[C.min_over(poses,range(N),nf[:-2],lambda P,k:distance(u,P,k),0.),
                      C.min_over(poses,list(range(c0))+[c0]+list(range(o0,N)),nf[-2:],lambda P,k:distance(u,P,k),0.)]
                target=min(vals,key=lambda v:v[0])
            else:target=C.min_over(poses,range(N),nf,lambda P,k:distance(u,P,k),0.)
            put(s+'_target_nonfinger',target,0.)
            # Released object stays the current target until the withdrawal completes; all later frames use B.
            st=list(range(B[s]['retreat'][1],N))
            if st:put(s+'_released_object',C.min_over(poses,st,fingers,lambda P,k:distance(u,P,k),.03),.03)
        # Bottle versus cup: B tier throughout the pouring and carrying interaction.
        best,at=9.,-1;bw,aw=9.,-1
        import itertools
        corners={u:np.array(list(itertools.product(*zip(g[u]['lo'],g[u]['hi'])))) for u in obj}
        for k in range(N):
            boxes={u:corners[u]@obj[u][k,:3,:3].T+obj[u][k,:3,3] for u in obj}
            L,H=boxes['cup'],boxes['bottle']
            lower=float(np.linalg.norm(np.maximum(0,np.maximum(L.min(0)-H.max(0),H.min(0)-L.max(0)))))
            inw=k in W
            cut=min(bw if inw else best,.042)
            if lower>=cut:d=lower
            else:
                T=obj['cup'][k];P=self.bodies['cup'].surf@T[:3,:3].T+T[:3,3];O=obj['bottle'][k]
                d=float(self.bodies['bottle'].dist((P-O[:3,3])@O[:3,:3],cutoff=cut).min())
            if inw and d<bw:bw,aw=d,k
            if (pt is None or not inw) and d<best:best,at=d,k
        put('bottle_cup',(best,at),.03)
        res['bottle_cup']['bound_above_4p2cm']=best>=.042
        res['info_bottle_cup_pourwin']={'m':float(bw),'step':int(aw)}
        if pt is not None:put('bottle_cup_pour',(bw,aw),float(pt.get('bottle_cup_m',.015)))
        cup_axis=np.einsum('kij,j->ki',obj['cup'][:,:3,:3],g['cup']['axis_vector'])
        tilt=np.degrees(np.arccos(np.clip(cup_axis[:,2],-1,1)))
        # while the bottle pours (the replayed real carries tilt the empty cup more on the way)
        lo,hi=B['right'].get('pour',[0,0])[0],B['right'].get('upright',[0,N])[1]
        res['cup_tilt_max_deg']=float(tilt.max());res['cup_tilt_pour_deg']=float(tilt[lo:hi+1].max()) if hi>lo else 0.
        if res['cup_tilt_pour_deg']>self.env._water_cfg['expert'].get('cup_tilt_max',20.):fail.append('cup_tilt')
        return {'min':res,'fail':fail}
