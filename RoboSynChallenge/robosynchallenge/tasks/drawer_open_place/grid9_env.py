"""drawer_open_place grid9 collection: demo-replay expert (demo_expert.py), per-step tracking of the drawer and the
tomato, the end-state acceptance (shared with the evaluation) and the placement ledger (DRAWER_LEDGER)."""
from __future__ import annotations
import json,os,time
from collections import deque
import numpy as np
import torch
from embodichain.lab.gym.utils.registration import register_env
from .drawer_open_place import DrawerOpenPlaceEnv
from .demo_expert import DrawerDemoExpert

@register_env('DrawerOpenPlaceRealAligned',max_episode_steps=1000)
class DrawerOpenPlaceRealAlignedEnv(DrawerOpenPlaceEnv):
    def __init__(self,cfg=None,**kwargs):
        self._drawer_track=None;self._drawer_meta=None;self._drawer_episode=0;self._drawer_cfg={};self._drawer_plan_failures=[]
        from .tomato_asset import tomato_urdf_initialization
        with tomato_urdf_initialization():
            super().__init__(cfg,**kwargs)
        # Let the launcher finally-block close recorder files on a stop signal.
        import signal,threading
        if threading.current_thread() is threading.main_thread():
            def interrupt(signum,frame):raise KeyboardInterrupt(f'drawer signal {signum}')
            signal.signal(signal.SIGINT,interrupt);signal.signal(signal.SIGTERM,interrupt)
        if self.num_envs!=1:raise ValueError('Drawer grid9 supports one environment per process')
        self._drawer_cfg=(getattr(self,'action_config',None) or {}).get('python_expert',{})
        self._drawer_rng=np.random.default_rng(self.cfg.seed)
        self._drawer_expert=DrawerDemoExpert(self,self._drawer_rng,self._drawer_cfg.get('expert',{}))

    def _choose_handle(self):
        """Handle height of this episode (cm above the table at scale 1): uniform over the region's handle_heights_cm
        (env DRAWER_HANDLE_H forces one); the upper drawer is rebuilt from that height's URDF when it changes."""
        from .drawer_layout import HANDLE_H_DEFAULT, handle_urdf
        if getattr(self,'_drawer_region',None) is None:
            from pathlib import Path
            f=Path(__file__).resolve().parents[3]/'configs/drawer_open_place/grid9/region.json'
            self._drawer_region=json.loads(f.read_text()) if f.exists() else {}
        hs=self._drawer_region.get('handle_heights_cm',[HANDLE_H_DEFAULT])
        force=os.environ.get('DRAWER_HANDLE_H')
        h=float(force) if force else float(hs[int(self._drawer_rng.integers(len(hs)))])
        fp=os.environ.get('DRAWER_HANDLE_URDF') or handle_urdf(h)
        art=self.sim.get_articulation('drawer')
        if os.path.basename(str(art.cfg.fpath))!=os.path.basename(fp):
            from .tomato_asset import recreate_drawer
            recreate_drawer(self,fp)
        self._drawer_handle_h=h
        from .drawer_layout import POST_LEN
        self._drawer_post=float(os.environ.get('DRAWER_POST_LEN',POST_LEN))   # test variants only

    def _initialize_episode(self,env_ids=None,**kwargs):
        from .tomato_asset import recreate_tomato
        self._choose_handle()
        recreate_tomato(self)
        return super()._initialize_episode(env_ids,**kwargs)

    def _matrix(self,uid,link=None):
        if link is None:return self.sim.get_asset(uid).get_local_pose(to_matrix=True)[0].cpu().numpy()
        return self.sim.get_articulation(uid).get_link_pose(link,to_matrix=True)[0].cpu().numpy()

    def _center(self):
        T=self._matrix('duck');sc=getattr(self,'_drawer_layout',{}).get('tomato_scale',.9)
        return T[:3,:3]@np.array([0.,0.,.035*sc])+T[:3,3]

    def _start_tracking(self):
        q=self.robot.get_qpos()[0].cpu().numpy()
        self._drawer_track={'k':0,'center0':self._center().tolist(),'root0':self._matrix('drawer','outer_box').tolist(),
          'lower0':self._matrix('drawer_background','outer_box').tolist(),'lowerq0':self.sim.get_articulation('drawer_background').get_qpos()[0].cpu().numpy().tolist(),
          'q_prev':q,'max_step':0.,'limit_margin':9.,'max_lift':0.,'cabinet_move':0.,'cabinet_rot_deg':0.,'lower_move':0.,'lower_q_delta':0.,
          'stable_history':deque(maxlen=5),'grip_hold':{'left':[],'right':[]},'release_q':None,'release_back':0.,'last':{},'end_ok':False}

    def create_demo_action_list(self,*args,**kwargs):
        layout=self._drawer_layout
        expected=np.array([*layout['tomato_xy'],.825+.02592978*layout['tomato_scale']])
        error=float(np.linalg.norm(self._center()-expected))
        if error>.005:
            self._drawer_plan_failures.append({'fail':'initial_layout','error_m':error})
            return None
        for attempt in range(int(self._drawer_cfg.get('plan_attempts',30))):
            A,meta=self._drawer_expert.plan()
            if A is not None:
                meta['bounds']={s:{n:list(v) for n,v in b.items()} for s,b in meta['bounds'].items()}
                meta['plan_attempts']=attempt+1;self._drawer_meta=meta;self._start_tracking()
                return torch.as_tensor(A,dtype=torch.float32)[:,None,:]
            self._drawer_plan_failures.append(meta)
            print('DRAWER_PLAN_REJECT',attempt+1,meta.get('fail'),flush=True)
        return None

    def _step_tracking(self):
        if self._drawer_track is None:self._start_tracking()
        t=self._drawer_track;k=t['k'];t['k']+=1;r=self.robot
        q=r.get_qpos()[0].cpu().numpy();lim=r.body_data.qpos_limits[0].cpu().numpy()
        grip={};tcp={}
        for side in ['left','right']:
            ids=r.get_joint_ids(side+'_arm',remove_mimic=True);gids=r.get_joint_ids(side+'_eef')
            t['max_step']=max(t['max_step'],float(np.abs(q[ids]-t['q_prev'][ids]).max()))
            t['limit_margin']=min(t['limit_margin'],float(np.minimum(q[ids]-lim[ids,0],lim[ids,1]-q[ids]).min()))
            grip[side]=float(np.mean((q[gids]-lim[gids,0])/(lim[gids,1]-lim[gids,0]))*100)
            tcp[side]=r.compute_fk(qpos=torch.as_tensor(q[ids],device=self.device)[None],name=side+'_arm',to_matrix=True)[0].cpu().numpy()[:3,3]
            if self._drawer_meta:
                b=self._drawer_meta['bounds'][side]
                if b['close'][1]+3<=k<b['open'][0]:t['grip_hold'][side].append(grip[side])
        t['q_prev']=q
        C=self._center();t['max_lift']=max(t['max_lift'],float(C[2]-t['center0'][2]));t['stable_history'].append(C.tolist())
        root=self._matrix('drawer','outer_box');root0=np.array(t['root0']);lower=self._matrix('drawer_background','outer_box')
        t['cabinet_move']=max(t['cabinet_move'],float(np.linalg.norm(root[:3,3]-root0[:3,3])))
        angle=np.degrees(np.arccos(np.clip((np.trace(root0[:3,:3].T@root[:3,:3])-1)/2,-1,1)))
        t['cabinet_rot_deg']=max(t['cabinet_rot_deg'],float(angle));t['lower_move']=max(t['lower_move'],float(np.linalg.norm(lower[:3,3]-np.array(t['lower0'])[:3,3])))
        lq=self.sim.get_articulation('drawer_background').get_qpos()[0].cpu().numpy();t['lower_q_delta']=max(t['lower_q_delta'],float(np.abs(lq-t['lowerq0']).max()))
        draw=float(self.sim.get_articulation('drawer').get_qpos()[0,0]);handle=self._matrix('drawer','handle_xpos')[:3,3]
        if self._drawer_meta:
            left_open=self._drawer_meta['bounds']['left']['open'][0]
            if k==left_open:
                t['release_tcp']=tcp['left'].tolist();t['release_handle']=handle.tolist()
                t['release_tomato_center']=C.tolist()
            b=self._drawer_meta['bounds']['right']
            if k==b['open'][0]:t['release_q']=draw
            if k==b['pull'][0]:t['pull_start_q']=draw
            if t['release_q'] is not None and b['open'][0]<=k<b['lift_off'][1]:t['release_back']=max(t['release_back'],t['release_q']-draw)
        inner=self._matrix('drawer','inner_box');sc=getattr(self,'_drawer_layout',{}).get('cabinet_scale',1.)
        local=(C-inner[:3,3])@inner[:3,:3]
        inside=bool(np.all(np.abs(local[:2])<=.07*sc) and .007*sc<=local[2]<=.0665*sc)
        history=np.asarray(t['stable_history']);stable=bool(len(history)==5 and np.linalg.norm(history-history[-1],axis=1).max()<=.001)
        right_clear=float(np.linalg.norm(tcp['right']-handle))
        official=float(np.linalg.norm(self._matrix('duck')[:2,3]-root[:2,3]))<=.1
        end=draw>=.07 and inside and stable and t['max_lift']>=.10 and grip['right']>=30 and right_clear>=.03 and grip['left']>=58
        t['end_ok']=bool(end);t['last']={'drawer_q':draw,'center':C.tolist(),'inner_local':local.tolist(),'inside':inside,'stable5':stable,'gripper_mm':grip,'right_clear':right_clear,'official_success':bool(official),'official_origin_distance_m':float(np.linalg.norm(self._matrix('duck')[:2,3]-root[:2,3])),'tomato_axis_tilt_deg':float(np.degrees(np.arccos(np.clip(abs(self._matrix('duck')[2,1]),0,1)))),'center_distance_m':float(np.linalg.norm(C[:2]-root[:2,3])),'center_relative_handle':(C-handle).tolist()}
        return bool(end)

    def _finalize_episode(self):
        """Check settling after recording, without env.step or recorder writes."""
        t=self._drawer_track;m=self._drawer_meta
        if not t or not m or t['k']<m['T'] or 'postcheck' in t:return
        recorded_k=t['k'];recorded_end=dict(t['last']);history=[]
        for _ in range(int(self._drawer_cfg.get('postcheck_steps',12))):
            self.sim.update(step=self.cfg.sim_steps_per_control)
            self.compute_task_state()
            history.append(dict(t['last']))
        t['postcheck']={'steps':len(history),'recorded_steps':recorded_k,'recorded_end':recorded_end,
            'history':history,'stable5_at_end':t['last']['stable5']}
        t['k']=recorded_k
        try:t['visual_check']=self._tomato_visual_check()
        except Exception as ex:t['visual_check']={'error':str(ex)}

    def _tomato_visual_check(self):
        """End-state tilt of the tomato and how far its visual mesh (not its thin collision cylinder) reaches below the
        drawer floor or through the drawer walls (mm; recorded only, user 11-13: any orientation counts)."""
        if getattr(self,'_tomato_vis',None) is None:
            from pathlib import Path
            f=Path(__file__).resolve().parents[3]/'assets/tomato/tomato_asset_simready/asset_simready.obj'
            V=np.array([[float(x) for x in l.split()[1:4]] for l in open(f) if l.startswith('v ')])
            self._tomato_vis=V[::max(1,len(V)//3000)]
        lay=getattr(self,'_drawer_layout',{});ts=lay.get('tomato_scale',.9);s=lay.get('cabinet_scale',1.)
        M=self._matrix('duck');inner=self._matrix('drawer','inner_box')
        P=(self._tomato_vis*ts)@M[:3,:3].T+M[:3,3]
        L=(P-inner[:3,3])@inner[:3,:3]
        floor=.0273*.35*s;wall_top=.19*.35*s;half=.08*s
        low=L[:,2]<wall_top
        wall=np.maximum(np.abs(L[low,:2])-half,0).max() if low.any() else 0.
        return {'tilt_deg':float(np.degrees(np.arccos(np.clip(abs(M[2,1]),0,1)))),
                'below_floor_mm':float(max(0.,floor-L[:,2].min())*1000),'through_wall_mm':float(wall*1000)}

    def _accept(self):
        t=self._drawer_track
        if t is None:return {'ok':False,'checks':{'no_tracking':False}}
        m=self._drawer_meta
        checks={'end_state':t['end_ok'],'max_step':t['max_step']<=.055,'limits':t['limit_margin']>=-.002,
          'cabinet':t['cabinet_move']<=.005 and t['cabinet_rot_deg']<=2,'lower':t['lower_move']<=.005 and t['lower_q_delta']<=.002,
          'release_back':t['release_back']<=.005}
        if 'postcheck' in t:
            checks['recorded_inside']=t['postcheck']['recorded_end']['inside']
            checks['postcheck_inside']=all(x['inside'] for x in t['postcheck']['history'])
        if m:
            layout=m['layout']
            expected=np.array([*layout['tomato_xy'],.825+.02592978*layout['tomato_scale']])
            checks['initial_layout']=float(np.linalg.norm(np.array(t['center0'])-expected))<=.005
            checks['plan_clearance']=not m.get('clearance',{}).get('fail') and bool(m.get('clearance',{}).get('every_step'))
            lo,hi=self._drawer_expert.cfg['total']
            checks['complete']=t['k']>=m['T'];checks['length']=lo<=m['T']<=hi
        return {'ok':all(checks.values()),'checks':checks}

    def compute_task_state(self,**kwargs):
        if getattr(self,'_drawer_ready',False):self._step_tracking()
        zero=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        return zero,zero,{}

    def is_task_success(self,*args,**kwargs):
        return torch.tensor([self._accept()['ok']],device=self.device)

    def _write_ledger(self, save_requested=True):
        if self._drawer_meta is None or self._drawer_track is None:return
        t=self._drawer_track;rec={'time':time.strftime('%F %T'),'pid':os.getpid(),'seed':self.cfg.seed,'episode':self._drawer_episode,
            'saved':bool(save_requested and self.is_task_success()[0]),'task_success':bool(self.is_task_success()[0]),'accept':self._accept(),'meta':self._drawer_meta,
            'track':{k:v for k,v in t.items() if k not in ['q_prev','stable_history','root0','lower0']},'plan_failures':self._drawer_plan_failures,
            'cam_check':getattr(self,'_tr_cam_rec',None),
            'distractors':[{'pushed':h.__self__._pushed,'moved':h.__self__.last_moved,'placed':h.__self__.last_placement} for h in getattr(self,'after_demo_plan_hooks',[]) if hasattr(h,'__self__') and hasattr(h.__self__,'last_moved')]}
        path=os.environ.get('DRAWER_LEDGER')
        if path:
            with open(path,'a') as f:f.write(json.dumps(rec,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n')
        self._drawer_plan_failures=[]

    def reset(self,seed=None,options=None):
        self._finalize_episode()
        if self._drawer_meta is None and self._drawer_plan_failures:
            path=os.environ.get('DRAWER_LEDGER')
            if path:
                rec={'time':time.strftime('%F %T'),'pid':os.getpid(),'seed':self.cfg.seed,
                     'episode':self._drawer_episode,'saved':False,'task_success':False,
                     'planned':False,'layout':getattr(self,'_drawer_layout',{}),
                     'plan_failures':self._drawer_plan_failures}
                with open(path,'a') as f:f.write(json.dumps(rec)+'\n')
            self._drawer_episode+=1
        if getattr(self,'_drawer_meta',None):self._write_ledger((options or {}).get('save_data',True));self._drawer_episode+=1
        self._drawer_ready=False
        obs,info=super().reset(seed=seed,options=options)
        self.sim.update(step=2)
        obs=self.get_obs(**(options or {}))
        chk=self._drawer_cfg.get('cam_check')
        if chk:
            from robosynchallenge.tasks.table_rearrangement.table_rearrangement import TableRearrangementEnv
            obs=TableRearrangementEnv._tr_check_cameras(self,obs,chk,options or {})
        self._drawer_meta=None;self._drawer_plan_failures=[];self._start_tracking();self._drawer_ready=True
        return obs,info
