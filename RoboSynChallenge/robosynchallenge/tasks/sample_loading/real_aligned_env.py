"""Strict collection acceptance and per-episode records for SampleLoading grid9."""
from __future__ import annotations
import json,math,os,time
import numpy as np
import torch
from embodichain.lab.gym.utils.registration import register_env
from .sample_loading import SampleLoadingEnv
from .real_aligned_expert import SampleLoadingExpert


def _json(x):
 return x.tolist() if hasattr(x,'tolist') else str(x)


@register_env('SampleLoadingGrid9',max_episode_steps=1000)
class SampleLoadingGrid9Env(SampleLoadingEnv):
 def __init__(self,cfg=None,**kwargs):
  self._sl_meta=None;self._sl_track=None;self._sl_episode=0;self._sl_failures=[]
  super().__init__(cfg,**kwargs)
  self._sl_cfg=(kwargs.get('action_config') or {}).get('python_expert',{})
  self._sl_rng=np.random.default_rng(self.cfg.seed)
  ecfg=self._sl_cfg.get('expert',{})
  if ecfg.get('planner')=='demo_replay':
   from .demo_expert import SampleLoadingDemoExpert
   self._sl_expert=SampleLoadingDemoExpert(self,self._sl_rng,ecfg)
  else:self._sl_expert=SampleLoadingExpert(self,self._sl_rng,ecfg)

 def create_demo_action_list(self,*args,**kwargs):
  if getattr(self,'_sl_layout',{}).get('valid'):
   from .layout import tube_rack_clearance
   tube,rack=self._pose('cube'),self._pose('rack')
   gap=tube_rack_clearance(tube[:2,3],math.degrees(math.atan2(tube[1,2],tube[0,2])),rack[:2,3],math.degrees(math.atan2(rack[1,0],rack[0,0])))
   self._sl_layout['settled_axis_rack_m']=gap
   self._sl_layout['valid']=gap>=self._sl_layout.get('min_gap',.065)-.005
  if not getattr(self,'_sl_layout',{}).get('valid',True):
   self._sl_failures.append({'fail':'initial_tube_rack_clearance','layout':self._sl_layout})
   return None
  if not getattr(self,'_sl_visibility',{'ok':True})['ok']:
   self._sl_failures.append({'fail':'camera_visibility','layout':getattr(self,'_sl_layout',{}),'detail':self._sl_visibility})
   return None
  black=getattr(self,'_tr_cam_rec',{}).get('final',{})
  if any(black.get(cam,0)>float(self._sl_cfg.get('cam_check',{}).get('black_max',.2)) for cam in ['cam_left_wrist','cam_right_wrist']):
   self._sl_failures.append({'fail':'camera_black','layout':getattr(self,'_sl_layout',{}),'detail':black})
   return None
  for attempt in range(int(self._sl_cfg.get('plan_attempts',40))):
   act,meta=self._sl_expert.plan()
   meta.setdefault('layout',getattr(self,'_sl_layout',{}))
   if act is not None:
    meta['plan_attempts']=attempt+1;self._sl_meta=meta
    self._sl_track={'k':0,'q_prev':self.robot.get_qpos()[0].cpu().numpy(),'tube0':self._pose('cube'),
                    'rack0':self._pose('rack'),'max_lift':0.,'max_step':0.,'rack_move':0.,'rack_tilt':0.,
                    'stable':0,'right_grip':[],'left_grip':[],'left_relative':[],'actual_actions':[],
                    'native_success':False,'materials_initial':getattr(self,'_sl_material_state',{}).copy(),'last':{},'end_tubes':[],'distractor_move':0.,'distractor_rot_deg':0.}
    return torch.as_tensor(act,dtype=torch.float32)[:,None,:]
   self._sl_failures.append(meta)
  return None

 def _pose(self,uid):return self.sim.get_rigid_object(uid).get_local_pose(to_matrix=True)[0].cpu().numpy()

 def _gap(self,side,q):
  ids=self.robot.get_joint_ids(side+'_eef');lim=self.robot.body_data.qpos_limits[0].cpu().numpy()
  return float(np.mean((q[ids]-lim[ids,0])/(lim[ids,1]-lim[ids,0])))*.1

 def compute_task_state(self,**kwargs):
  zeros=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
  if self._sl_track is None:return zeros,zeros,{}
  t,m=self._sl_track,self._sl_meta;k=t['k'];q=self.robot.get_qpos()[0].cpu().numpy();B=m['bounds'];geo=self._sl_expert.geometry
  tube,rack=self._pose('cube'),self._pose('rack');tcp={};gaps={};actual=np.zeros(14)
  for s,off in [('left',0),('right',7)]:
   ids=self._sl_expert.ids[s];tcp[s]=self._sl_expert.fk(s,q[ids]);gaps[s]=self._gap(s,q)
   actual[off:off+6]=q[ids];actual[off+6]=gaps[s]/.1
   t['max_step']=max(t['max_step'],float(np.abs(q[ids]-t['q_prev'][ids]).max()))
   if B[s]['close'][1]+4<=k<B[s]['open'][0]:t[s+'_grip'].append(gaps[s])
  t['actual_actions'].append(actual)
  if k>=B['left']['open'][1]:t['end_tubes'].append(tube.copy())
  t['max_lift']=max(t['max_lift'],float(tube[2,3]-t['tube0'][2,3]))
  # tube in the hands at the key steps (planned: meta rel_right / rel_left / release_tube)
  for key,side,k0 in [('right_closed','right',B['right']['close'][1]+3),('left_closed','left',B['left']['close'][1]+3),('left_release','left',B['left']['open'][0])]:
   if k==k0:t.setdefault('keys',{})[key]={'tube':tube.round(5).tolist(),'tcp':tcp[side].round(5).tolist(),'rel':(np.linalg.inv(tcp[side])@tube).round(5).tolist(),
                                         'tilt_deg':round(math.degrees(math.acos(float(np.clip(abs(tube[2,2]),-1,1)))),2)}
  t['rack_move']=max(t['rack_move'],float(np.linalg.norm(rack[:3,3]-t['rack0'][:3,3])))
  racktilt=math.degrees(math.acos(float(np.clip(rack[2,2],-1,1))));t['rack_tilt']=max(t['rack_tilt'],racktilt)
  if B['right']['open'][1]+4<=k<B['left']['open'][0]:t['left_relative'].append((np.linalg.inv(tcp['left'])@tube)[:3,3])
  local=np.linalg.inv(rack)@tube;axis=local[:3,2];bottom=float(local[2,3]-geo['tube_bounds'][1][2]*axis[2]);angle=math.degrees(math.acos(float(np.clip(tube[2,2],-1,1))))
  if k>=B['left']['insert'][0] and bottom<=geo['top'] and 'insertion_crossing_frame' not in m:m['insertion_crossing_frame']=k
  if axis[2]>1e-6:cross=local[:2,3]+(geo['top']-local[2,3])/axis[2]*axis[:2]
  else:cross=np.array([np.inf,np.inf])
  hole_dist=float(np.abs(np.array(geo['holes'])-cross).max(axis=1).min());vel=float(torch.linalg.norm(self.sim.get_rigid_object('cube').body_data.lin_vel[0]))
  opened=all(v>.044 for v in gaps.values())
  ok=bool(hole_dist<geo['hole_width']/2 and bottom<geo['top']-.003 and bottom>=geo['tray_top']-.003 and angle<10 and vel<.05 and racktilt<10 and opened and k>=B['left']['open'][1])
  t['stable']=t['stable']+1 if ok else 0
  native,_=super()._evaluate_task_state();t['native_success']=bool(native[0])
  t['last']={'hole_axis_distance':hole_dist,'bottom':bottom,'tilt_deg':angle,'velocity':vel,'gaps':gaps,'rack_tilt_deg':racktilt,'single_frame':ok}
  for hook in getattr(self,'after_demo_plan_hooks',[]):
   owner=getattr(hook,'__self__',None)
   for uid,(_,T0) in (getattr(owner,'_ref',None) or {}).items():
    T1=self._pose(uid);d=float(np.linalg.norm(T1[:3,3]-T0[:3,3]));r=math.degrees(math.acos(float(np.clip((np.trace(T0[:3,:3].T@T1[:3,:3])-1)/2,-1,1))))
    t['distractor_move']=max(t['distractor_move'],d);t['distractor_rot_deg']=max(t['distractor_rot_deg'],r)
  t['q_prev']=q;t['k']+=1
  return zeros,zeros,{'sl_stable':t['stable'],'sl_native_success':t['native_success']}

 def _accept(self):
  t,m=self._sl_track,self._sl_meta
  if t is None:return {'ok':False,'checks':{'executed':False}}
  rel=np.array(t['left_relative']);slip=float(np.ptp(rel,axis=0).max()) if len(rel)>3 else float('inf')
  grip={s:float(np.median(t[s+'_grip'])) if t[s+'_grip'] else float('nan') for s in ['left','right']}
  validation=self._final_validation() if t['k']>=m['T'] else {}
  checks={'complete':t['k']>=m['T'],'stable':t['stable']>=8,'right_lift':t['max_lift']>=.10,
          'left_solo':len(rel)>=8 and slip<=.01,'grip':abs(grip['right']-.0242)<=.003 and abs(grip['left']-.023)<=.003,
          'distractors':t['distractor_move']<=.02 and t['distractor_rot_deg']<=15,
          'rack':t['rack_move']<=.02 and t['rack_tilt']<10,'max_step':t['max_step']<=self._sl_expert.cfg.get('max_step_accept',.055),
          'length':(lambda lo,hi:lo<=m['T']<=hi)(*self._sl_expert.cfg.get('total',(354,561))),'official_success':t['native_success'],'executed_clearance':not validation.get('clearance',{'fail':['incomplete']})['fail'],
          'released_distance':validation.get('finger_tube_min_m',0)>.01,'planned_clearance':not m.get('clearance',{}).get('fail',[]) and 'clearance' in m}
  return {'ok':bool(all(checks.values())),'checks':checks,'grip_median_m':grip,'left_slip_m':slip,'validation':validation}

 def _final_validation(self):
  t,m=self._sl_track,self._sl_meta
  if 'final_validation' in t:return t['final_validation']
  from robosynchallenge.tasks.click_bell.arm_clearance import ConvexBody
  act=np.asarray(t['actual_actions']);ex=self._sl_expert
  cl=ex.check_sl_clearance(act,m,self._pose('rack'),expected_aperture=False)
  C=ex._sl_clearance;poses=C.poses(act[-8:]);dist=float('inf')
  if not hasattr(self,'_sl_tube_hull'):
   verts=self.sim.get_rigid_object('cube').get_vertices(scale=True)[0].cpu().numpy()
   self._sl_tube_hull=ConvexBody(verts)
  for k,T in enumerate(t['end_tubes'][-8:]):
   body=self._sl_tube_hull.place(T,1.)
   for side in ['left','right']:
    d=float(body.dist(C.world(poses,[side+'_link7',side+'_link8'],k)).min());dist=min(dist,d)
  if len(t['end_tubes'])<8:dist=0.
  t['final_validation']={'clearance':cl,'finger_tube_min_m':dist,
                        'j6_ranges':{s:[float(act[:,j].min()),float(act[:,j].max())] for s,j in [('left',5),('right',12)]}}
  return t['final_validation']

 def is_task_success(self,**kwargs):
  return torch.tensor([self._accept()['ok']],dtype=torch.bool,device=self.device)

 def _write_ledger(self):
  if self._sl_meta is None or self._sl_track is None:
   path=os.environ.get('SL_LEDGER')
   if path and self._sl_failures:
    with open(path,'a') as f:f.write(json.dumps({'time':time.strftime('%F %T'),'pid':os.getpid(),'saved':False,'phase':'planning','meta':{'layout':getattr(self,'_sl_layout',{})},'plan_failures':self._sl_failures},default=_json)+'\n')
    self._sl_failures=[]
   return
  t=self._sl_track;acc=self._accept();saved=bool(self.is_task_success()[0]);path=os.environ.get('SL_LEDGER')
  rec={'time':time.strftime('%F %T'),'pid':os.getpid(),'seed':self.cfg.seed,'episode':self._sl_episode,
       'saved':saved,'accept':acc,'meta':self._sl_meta,'plan_failures':self._sl_failures,'cam_check':getattr(self,'_tr_cam_rec',None),'visibility':getattr(self,'_sl_visibility',None),
       'track':{k:v for k,v in t.items() if k not in ['q_prev','tube0','rack0','actual_actions','left_relative','right_grip','left_grip','end_tubes']}}
  if path:
   with open(path,'a') as f:f.write(json.dumps(rec,default=_json)+'\n')
  self._sl_failures=[];self._sl_episode+=1

 def reset(self,seed=None,options=None):
  self._write_ledger()
  # Keep the previous track during base reset: the recorder queries is_task_success there.
  obs,info=super().reset(seed=seed,options=options)
  self._sl_meta=None;self._sl_track=None
  chk=getattr(self,'_sl_cfg',{}).get('cam_check')
  if chk:
   from robosynchallenge.tasks.table_rearrangement.table_rearrangement import TableRearrangementEnv
   obs=TableRearrangementEnv._tr_check_cameras(self,obs,chk,options or {})
  vis=getattr(self,'_sl_cfg',{}).get('visibility')
  if vis:obs=self._check_visibility(obs,vis,options or {})
  return obs,info

 def _check_visibility(self,obs,cfg,options):
  import cv2,itertools
  from embodichain.lab.gym.envs.managers.cfg import SceneEntityCfg
  from embodichain.lab.gym.envs.managers.randomization.visual import randomize_camera_extrinsics,randomize_camera_intrinsics
  # DexSim returns the rendered camera pose in OpenGL axes (right/up/back).
  # Projection uses OpenCV axes (right/down/forward).
  camera=self.sim.get_sensor('cam_high');ids=torch.arange(self.num_envs,device=self.device);entity=SceneEntityCfg(uid='cam_high')
  geo=self._sl_expert.geometry;L,W,H=geo['extent'];boxes={'cube':np.array(geo['tube_bounds']),'rack':np.array([[-L/2,-W/2,0],[L/2,W/2,H]])}
  corners={u:np.array(list(itertools.product(*zip(b[0],b[1])))) for u,b in boxes.items()}
  limits=cfg['minimum_visible'];rec={'redraws':0}
  for attempt in range(int(cfg.get('max_redraw',20))+1):
   C=camera.get_arena_pose(to_matrix=True)[0].cpu().numpy();K=camera.get_intrinsics()[0].cpu().numpy();fractions={}
   for uid,P in corners.items():
    T=self._pose(uid);world=P@T[:3,:3].T+T[:3,3];pc=((world-C[:3,3])@C[:3,:3])*np.array([1.,-1.,-1.]);uv=pc@K.T;uv=(uv[:,:2]/uv[:,2:]).astype(np.float32)
    hull=cv2.convexHull(uv).reshape(-1,2);area=cv2.contourArea(hull);visible,_=cv2.intersectConvexConvex(hull,np.array([[0,0],[640,0],[640,480],[0,480]],np.float32))
    fractions[uid]=float(np.clip(visible/max(area,1e-6),0,1)) if (pc[:,2]>0).all() else 0.
   ok=all(fractions[u]>=v for u,v in limits.items());rec.update(ok=ok,fractions=fractions,redraws=attempt)
   if ok or attempt==int(cfg.get('max_redraw',20)):break
   randomize_camera_extrinsics(self,ids,entity_cfg=entity,**cfg['extrinsics'])
   randomize_camera_intrinsics(self,ids,entity_cfg=entity,**cfg['intrinsics'])
  self._sl_visibility=rec
  return self.get_obs(**options) if rec['redraws'] else obs
