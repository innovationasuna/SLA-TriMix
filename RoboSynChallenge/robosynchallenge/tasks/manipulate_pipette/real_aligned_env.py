"""移液枪采集验收、逐步物理记录和 PIP_LEDGER；不改变官方配置行为。"""
from __future__ import annotations
import json,math,os,time
from pathlib import Path
import numpy as np
import torch
from .real_aligned_expert import PipRealAlignedExpert,PIP_CAP

class PipRealAlignedMixin:
 def _pip_init(self):
  self._pip_cfg=(getattr(self,'action_config',None) or {}).get('python_expert')
  if self._pip_cfg is not None and not self._pip_cfg.get('collection_ready',True):
   raise RuntimeError('manipulate_pipette grid9 is not ready: unstable physical pressing and incomplete range validation; see the task report.')
  self._pip_meta=self._pip_track=None;self._pip_episode=0;self._pip_plan_failures=[]
  if self._pip_cfg is not None and not os.environ.get('PIP_LEDGER'):
   # collect.sh assigns a batch-specific dataset path; infer the same batch's ledger without changing its workers.
   for configs in getattr(self.dataset_manager,'_mode_functor_cfgs',{}).values():
    for config in configs:
     sp=getattr(config,'params',{}).get('save_path')
     if sp:
      path=Path(sp).absolute()
      if path.name=='data' and path.parent.parent.name=='batches':
       os.environ['PIP_LEDGER']=str(path.parent.parent.parent/'ledger'/(path.parent.name+'.jsonl'))

  if self._pip_cfg is not None:
   self._pip_expert=PipRealAlignedExpert(self,np.random.default_rng(self.cfg.seed),self._pip_cfg.get('expert',{}))
 def _pip_plan(self):
  for attempt in range(int(self._pip_cfg.get('plan_attempts',40))):
   act,m=self._pip_expert.plan()
   if act is not None:
    m['plan_attempts']=attempt+1;m['cells']=m.get('layout',{}).get('cells');self._pip_meta=m
    self._pip_start_track();self._pip_act=torch.as_tensor(act,dtype=torch.float32)[:,None,:];return self._pip_act
   self._pip_plan_failures.append({'reason':m,'clearance':getattr(self._pip_expert,'last_clearance',None)})
  self._pip_write_plan_failure();return None
 def _pip_obj(self,uid):
  o=self.sim.get_articulation(uid) if uid=='pipette' else self.sim.get_rigid_object(uid)
  return o.get_local_pose(to_matrix=True)[0].cpu().numpy()
 def _pip_tcp(self,q,side):
  ids=self.robot.get_joint_ids(f'{side}_arm',remove_mimic=True)
  return self.robot.compute_fk(qpos=torch.as_tensor(q[ids],dtype=torch.float32,device=self.device)[None],name=f'{side}_arm',to_matrix=True)[0].cpu().numpy()
 def _pip_gap(self,q,side):
  ids=self.robot.get_joint_ids(f'{side}_eef',remove_mimic=False)
  return float(np.abs(q[ids]).sum())
 def _pip_start_track(self):
  self._pip_track={'k':0,'pip0':self._pip_obj('pipette').tolist(),'beaker0':self._pip_obj('beaker1').tolist(),
    'button_min':0.,'button_final':0.,'press_count':0,'at_pressed':False,'max_lift':0.,'max_rot_lift':0.,'max_rot_press':0.,
    'beaker_move':0.,'beaker_tilt':0.,'hold_gap_m':[],'left_gap_m':[],'actual':[],'raw_q':[],'joint_names':list(self.robot.joint_names),'official_success':False,
    'limit_margin':9.,'pressed_geometry':None,'rel0':None,'end_clearance':0.,'grasp_gap_m':None,'accepted':None}
 def _pip_step(self):
  t,m=self._pip_track,self._pip_meta;k=t['k'];t['k']+=1
  q=self.robot.get_qpos()[0].cpu().numpy();P=self._pip_obj('pipette');H=self._pip_obj('beaker1')
  lim=self.robot.body_data.qpos_limits[0].cpu().numpy()
  ids=np.concatenate([self.robot.get_joint_ids(s+'_arm',remove_mimic=True) for s in ['left','right']])
  t['limit_margin']=min(t['limit_margin'],float(np.minimum(q[ids]-lim[ids,0],lim[ids,1]-q[ids]).min()))
  tr=self._pip_tcp(q,'right');tl=self._pip_tcp(q,'left');gR=self._pip_gap(q,'right');gL=self._pip_gap(q,'left')
  v=float(self.sim.get_articulation('pipette').get_qpos()[0,0]);t['button_min']=min(t['button_min'],v);t['button_final']=v
  tr_=PIP_CAP['travel']
  if v<=-tr_*.8 and not t['at_pressed']:t['press_count']+=1;t['at_pressed']=True
  elif v>-tr_*.3:t['at_pressed']=False
  t['max_lift']=max(t['max_lift'],float(P[2,3]-np.array(t['pip0'])[2,3]))
  b=m['bounds'];kc=b['right']['close'][1]
  if k==b['left']['approach'][0]-1 and self._pip_cfg.get('expert',{}).get('press_feedback',True):
   t['press_feedback']=self._pip_press_feedback(k+1)
  if k==b['left']['hold'][1]-1:t['pressed_geometry']={'dz':float(tl[2,3]-tr[2,3]),'dxy':float(np.linalg.norm(tl[:2,3]-tr[:2,3]))}
  if k==b['right']['hold'][1]-1:t['grasp_gap_m']=gR
  if k>=kc:
   t['hold_gap_m'].append(gR);t['left_gap_m'].append(gL)
   rel=np.linalg.inv(tr)@P
   if t['rel0'] is None:t['rel0']=rel.tolist()
   angle=math.degrees(math.acos(np.clip((np.trace(np.array(t['rel0'])[:3,:3].T@rel[:3,:3])-1)/2,-1,1)))
   key='max_rot_lift' if k<m['right_arrive'] else 'max_rot_press';t[key]=max(t[key],angle)
  H0=np.array(t['beaker0']);t['beaker_move']=max(t['beaker_move'],float(np.linalg.norm(H[:3,3]-H0[:3,3])))
  t['beaker_tilt']=max(t['beaker_tilt'],math.degrees(math.acos(np.clip(H[2,2],-1,1))))
  a=np.zeros(14)
  for side,o in [('left',0),('right',7)]:
   a[o:o+6]=q[self.robot.get_joint_ids(f'{side}_arm',remove_mimic=True)];a[o+6]=self._pip_gap(q,side)/.1
  t['actual'].append(a.tolist());t['raw_q'].append(q.tolist())
  C=self._pip_expert._clr
  poses=self._pip_expert.raw_poses({'names':t['joint_names'],'q':[q.tolist()]});pts=C.world(poses,['left_link7','left_link8'],0)
  center=P[:3,3]+(PIP_CAP['centre']+v)*P[:3,0];d=pts-center;along=d@P[:3,0];rad=np.linalg.norm(d-along[:,None]*P[:3,0],axis=1)
  t['end_clearance']=float(np.hypot(np.maximum(abs(along)-PIP_CAP['half'],0),np.maximum(rad-PIP_CAP['r'],0)).min())
  tip=P[:3,3]-.165*P[:3,0];t['tip_xy']=float(np.linalg.norm(tip[:2]-H[:2,3]));t['tip_z']=float(tip[2]);t['pip_tilt']=math.degrees(math.acos(np.clip(P[2,0],-1,1)))
  official,_=self._evaluate_task_state();t['official_success']=bool(official[0])
 def _pip_press_feedback(self,k0):
  """Re-target the left press on the measured pipette pose (the right hand has settled above the beaker): the held
  pipette sits a few mm off the pose predicted before the grasp, which put the closed fingers on the cap edge. The left
  rows from the approach on are translated by the cap offset (approach: ramped 0 -> 1, then fully) and solved again by
  IK, written in place into the action tensor being executed. Kept unchanged if the offset is > max_shift or IK fails."""
  m=self._pip_meta;b=m['bounds']['left'];c=self._pip_expert.cfg;act=self._pip_act
  P=self._pip_obj('pipette');Pp=np.array(m['geo']['pip_held'])
  d=c['press_depth'];cap_act=P[:3,3]+(PIP_CAP['top']-d)*P[:3,0];cap_plan=Pp[:3,3]+(PIP_CAP['top']-d)*Pp[:3,0]
  delta=cap_act-cap_plan;rec={'delta_m':delta.tolist(),'norm_m':float(np.linalg.norm(delta)),'applied':False}
  if np.linalg.norm(delta)>c.get('max_feedback_shift',.03) or np.linalg.norm(delta)<5e-4:
   rec['why']='too_large' if np.linalg.norm(delta)>=5e-4 else 'small';return rec
  a0,a1=b['approach'];end=b['retreat'][1];T=act.shape[0];ex=self._pip_expert
  def fk(q):
   return self.robot.compute_fk(qpos=torch.as_tensor(q,dtype=torch.float32,device=self.device)[None],name='left_arm',to_matrix=True)[0].cpu().numpy()
  def solve(Tq,seed):
   q=ex.ik('left',Tq,seed)
   return q if q is not None else ex.ik_any('left',Tq,[seed])
  row=lambda r:act[r,0,0:6].cpu().numpy().astype(np.float64)
  # approach: keep its interpolation, only its end moves; re-generated from the current waiting pose with the same length
  Tend=fk(row(a1-1));Tend[:3,3]+=delta
  qend=solve(Tend,row(a1-1))
  if qend is None:
   rec['why']='ik_approach_end';return rec
  seg=ex.segment('left',[row(k0-1),qend],a1-k0)
  if len(seg)!=a1-k0:
   t0=np.linspace(0,1,len(seg));t1=np.linspace(0,1,a1-k0);seg=np.stack([np.interp(t1,t0,seg[:,j]) for j in range(6)],1)
  new=[np.asarray(q,dtype=np.float64) for q in seg];prev=new[-1]
  # the rest (correction, align, press, hold, retreat): every row translated by the full offset
  for r in range(a1,min(end,T)):
   Tq=fk(row(r));Tq[:3,3]+=delta
   qn=solve(Tq,prev)
   if qn is None or np.abs(qn-prev).max()>c['max_step']+.01:
    rec['why']=f'ik_or_step@{r}';return rec
   new.append(qn);prev=qn
  if np.abs(np.diff(np.concatenate([row(k0-1)[None],np.array(new)]),axis=0)).max()>c['max_step']+.01:
   rec['why']='approach_step';return rec
  # the rows after the retreat hold the last left pose
  for i,qn in enumerate(new):act[k0+i,0,0:6]=torch.as_tensor(qn,dtype=act.dtype)
  for r in range(k0+len(new),T):act[r,0,0:6]=torch.as_tensor(new[-1],dtype=act.dtype)
  m['geo']['left_press_feedback']=(np.array(m['geo']['left_press'])+delta).tolist()
  rec['applied']=True;rec['rows']=[k0,k0+len(new)];return rec
 def _pip_accept(self):
  t,m=self._pip_track,self._pip_meta
  if t['accepted'] is not None:return t['accepted']
  if t['k']<m['T']:return {'ok':False,'checks':{'complete':False}}
  clr=self._pip_expert.check_clearance(np.asarray(t['actual']),m,self._pip_obj('beaker1'),raw={'names':t['joint_names'],'q':t['raw_q']})
  t['executed_clearance']=clr
  gap=t['grasp_gap_m'];b=m['bounds']
  owners=[getattr(h,'__self__',None) for h in getattr(self,'after_demo_plan_hooks',[])]
  owners=[o for o in owners if hasattr(o,'last_moved')]
  t['distractors']=[getattr(o,'last_moved',None) for o in owners]
  geo=t['pressed_geometry']
  kc=b['right']['close'][1];lg=np.asarray(t['left_gap_m'])
  for phase in ['press','hold','retreat']:
   a,z=b['left'][phase];t['left_gap_'+phase+'_max']=float(lg[a-kc:z-kc].max())
  left_closed=m.get('left_command_closed',False) and max(t['left_gap_press_max'],t['left_gap_hold_max'])<=.005 and lg[-1]<=.005  # real press readings: median 0, max 7.9 mm
  checks={'joint_limits':t['limit_margin']>=-1e-4,'distractors':not any(getattr(o,'_pushed',False) for o in owners),
   'paired_geometry':geo is not None and .028<=geo['dz']<=.085 and self._pip_expert.cfg['press_dxy'][0]<=geo['dxy']<=self._pip_expert.cfg['press_dxy'][1],
   'complete':t['k']>=m['T'],'lift':t['max_lift']>=.10,'press_once':t['press_count']==1,
   'press_depth':t['button_min']<=-.8*PIP_CAP['travel'],'rebound':t['button_final']>=-.1*PIP_CAP['travel'],'left_clear':t['end_clearance']>=.03,
   'grasp_gap':gap is not None and abs(gap-.0382)<=.003,
   'hold_gap':bool(t['hold_gap_m']) and min(t['hold_gap_m'])>=.0352 and max(t['hold_gap_m'])<=.0412,
   'rotation':max(t['max_rot_lift'],t['max_rot_press'])<=15.,
   'beaker':t['beaker_move']<=.01 and t['beaker_tilt']<=10.,'tip_in_beaker':t['tip_xy']<=.03 and t['tip_z']>=self._pip_expert.cfg['table_z'],
   'clearance':not clr['fail'],'left_closed':bool(left_closed)}
  t['accepted']={'ok':all(checks.values()),'checks':checks};return t['accepted']
 def _pip_ledger_path(self):
  path=os.environ.get('PIP_LEDGER') or self._pip_cfg.get('ledger')
  return Path(path) if path else None
 def _pip_append(self,record):
  p=self._pip_ledger_path()
  if p:
   p.parent.mkdir(parents=True,exist_ok=True)
   with p.open('a') as f:f.write(json.dumps(record,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n')
 def _pip_write_plan_failure(self):
  self._pip_append({'time':time.strftime('%F %T'),'pid':os.getpid(),'seed':self.cfg.seed,'kind':'planning_failed','saved':False,'layout':getattr(self,'_pip',None),'plan_failures':self._pip_plan_failures})
  self._pip_plan_failures=[]
 def _pip_write_ledger(self,save_allowed=True):
  if self._pip_track is None:return
  acc=self._pip_accept();track={k:v for k,v in self._pip_track.items() if k not in ['actual','raw_q','rel0','accepted']}
  self._pip_append({'time':time.strftime('%F %T'),'pid':os.getpid(),'seed':self.cfg.seed,'episode':self._pip_episode,
   'saved':bool(acc['ok'] and save_allowed),'save_allowed':save_allowed,'accept':acc,'official_success':track['official_success'],'track':track,'meta':self._pip_meta,'plan_failures':self._pip_plan_failures})
  self._pip_plan_failures=[]
 def _pip_check_cameras(self,obs,chk,options):
  from robosynchallenge.tasks.table_rearrangement.table_rearrangement import TableRearrangementEnv
  return TableRearrangementEnv._tr_check_cameras(self,obs,chk,options)
