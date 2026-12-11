"""Sample Loading expert fitted to the clean59 demonstrations.

All poses are arena/world poses. Tool +z points forward, +y opens the jaws.
Both arms start at zero; the right hand picks and erects the tube, the left
hand takes it below the right hand and releases it into a real-size rack.
The tube is never attached, teleported or constrained during execution.
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.spatial import cKDTree
from robosynchallenge.tasks.table_rearrangement.real_aligned_expert import TableRealAlignedExpert
from robosynchallenge.tasks.click_bell.arm_clearance import ArmClearance, ARM_LINKS, FINGERS

SEEDS = {
 'right_grasp':[.39558,1.97891,-1.18201,.04739,.93984,.32945],
 'right_handover':[.89464,1.14476,-.62605,-.34571,-.41521,.30901],
 'left_handover':[-.32645,1.43672,-.72641,-1.72535,1.21505,2.09310],
 'left_release':[-.08566,2.08026,-1.06086,-1.74461,1.23945,2.40585],
 'left_wait':[-.03672,.94223,-.69284,-.39945,.60224,.25642],
}
DEFAULTS = dict(table_z=.825,max_step=.05,grasp_offset=[.015,.03],grasp_dz=.005,
               handover_x=[.425,.455],handover_y=[.015,.04],handover_z=[.31,.35],
               grip_height_gap=[.055,.065],left_depth=.015,release_bottom=.065,
               clearance=True,correction_probability=.2)


def pose(R,p):
 T=np.eye(4);T[:3,:3]=R;T[:3,3]=p;return T


class SampleLoadingExpert(TableRealAlignedExpert):
 def __init__(self,env,rng,cfg=None):
  super().__init__(env,rng,{**DEFAULTS,**(cfg or {})})
  self.geometry=json.loads(Path('assets/sample_loading_real/geometry.json').read_text())

 def ik(self,side,T,seed):
  q=super().ik(side,T,seed)
  if q is None:return None
  lim=self.env.robot.body_data.qpos_limits[0,self.ids[side]].cpu().numpy()
  j6={'left':(-.674,2.623),'right':(-1.6584,1.3461)}[side]
  choices=[]
  # OPW may return the other spherical-wrist branch. Retain the nearest
  # physically equivalent branch within the demonstrated wrist range.
  for a,b in [(0,0),(-math.pi,math.pi),(math.pi,-math.pi),(-math.pi,-math.pi),(math.pi,math.pi)]:
   v=q.copy()
   if a:v[3]+=a;v[4]*=-1;v[5]+=b
   if np.any(v<lim[:,0]) or np.any(v>lim[:,1]) or not j6[0]<=v[5]<=j6[1]:continue
   if a:
    F=self.fk(side,v)
    if np.linalg.norm(F[:3,3]-T[:3,3])>.0005 or np.linalg.norm(F[:3,:3]-T[:3,:3])>.003:continue
   choices.append(v)
  return min(choices,key=lambda v:np.linalg.norm(v-np.asarray(seed))) if choices else None

 def ik_line(self,side,Ta,Tb,seed,step=.01):
  n=max(2,int(math.ceil(np.linalg.norm(Tb[:3,3]-Ta[:3,3])/step))+1)
  sl=Slerp([0,1],Rotation.from_matrix([Ta[:3,:3],Tb[:3,:3]]));qs=[];q=np.asarray(seed,dtype=float)
  for f in np.linspace(0,1,n)[1:]:
   T=pose(sl([f]).as_matrix()[0],(1-f)*Ta[:3,3]+f*Tb[:3,3]);qn=self.ik(side,T,q)
   if qn is None or np.abs(qn-q).max()>.5:
    print('SL_IK_LINE_FAIL',side,'f',f,'p',T[:3,3].round(4).tolist(),'seed',q.round(4).tolist(),'next',None if qn is None else qn.round(4).tolist(),flush=True)
    return None
   qs.append(qn);q=qn
  return qs

 def _choose_ik(self,side,T,seed,key=None):
  seeds=[seed]
  if key:seeds.append(SEEDS[key])
  for s in seeds:
   q=self.ik(side,T,s)
   if q is not None:return q
  return None

 def plan(self):
  g,c=self.rng,self.cfg;tz=c['table_z'];u=lambda a,b:float(g.uniform(a,b));ui=lambda a,b:int(g.integers(a,b+1))
  rob=self.env.robot
  q0={s:rob.get_qpos()[0,self.ids[s]].cpu().numpy() for s in ['left','right']}
  cube=self.env.sim.get_rigid_object('cube').get_local_pose(to_matrix=True)[0].cpu().numpy()
  rack=self.env.sim.get_rigid_object('rack').get_local_pose(to_matrix=True)[0].cpu().numpy()
  axis=cube[:3,2].copy();axis[2]=0;axis/=np.linalg.norm(axis)
  offset=u(*c['grasp_offset']);pre_h=u(.07,.09)
  def pickup(off,pitch,pre_pitch=None,lift_h=None):
   point=cube[:3,3]+off*axis;point[2]=tz+c['grasp_dz']+(.0015 if pitch==84 else 0.)
   th=math.radians(90-pitch);R=self._tool_R(math.sin(th)*axis+np.array([0.,0.,-math.cos(th)]),axis)
   grasp=pose(R,point);pre=grasp.copy();pre[2,3]+=pre_h
   if pre_pitch is not None:
    th=math.radians(90-pre_pitch);pre[:3,:3]=self._tool_R(math.sin(th)*axis+np.array([0.,0.,-math.cos(th)]),axis)
   q=self._choose_ik('right',grasp,SEEDS['right_grasp'],'right_grasp')
   if q is None:return None,'ik_right_grasp'
   up=self.ik_line('right',grasp,pre,q,step=.01)
   if up is None:return None,'ik_right_pre'
   raised=grasp.copy();raised[2,3]+=u(.06,.08) if lift_h is None else lift_h
   if pre_pitch is not None:raised[:3,:3]=pre[:3,:3]
   lift_path=self.ik_line('right',grasp,raised,q,step=.01)
   if lift_path is None:return None,'ik_right_lift'
   return (grasp,pre,raised,q,up,lift_path),None
  solved,fail=pickup(offset,86);pickup_variant=0
  if solved is None:
   # Keep the accepted original path. At the far edge, turn the wrist while
   # rising instead of holding a near-vertical tool against its j5 limit.
   for variant,(off,pitch,pp) in enumerate([(offset,86,70),(offset,84,65),(0.,84,65)],1):
    solved,fail=pickup(off,pitch,pp,.07)
    if solved is not None:offset=off;pickup_variant=variant;break
  if solved is None:return None,{'fail':fail}
  Tg,Tp,Tl,qg,qs_up,lift=solved;Rg=Tg[:3,:3];qp=qs_up[-1]
  yaw=math.radians(u(56,71));zr=np.array([math.cos(yaw),math.sin(yaw),0.])
  Rh=self._tool_R(zr,np.array([0.,0.,1.]))
  relR=np.linalg.inv(Tg)@cube
  Rh=Rotation.align_vectors([[0.,0.,1.]],[Rh@relR[:3,2]])[0].as_matrix()@Rh
  Ph=np.array([u(*c['handover_x']),u(*c['handover_y']),tz+u(*c['handover_z'])]);Th=pose(Rh,Ph)
  qh=self._choose_ik('right',Th,SEEDS['right_handover'],'right_handover')
  if qh is None:return None,{'fail':'ik_right_handover'}
  # A separate upright waypoint reproduces the lift -> erect -> present sequence.
  Ru=Slerp([0,1],Rotation.from_matrix([Rg,Rh]))([.75]).as_matrix()[0]
  Tu=pose(Ru,Tl[:3,3]+np.array([-.025,.015,.14]))
  qu=self._choose_ik('right',Tu,lift[-1],'right_handover');upright_variant=0
  if qu is None:
   for variant,f in enumerate([.5,.7,.85],1):
    Ta=pose(Ru,(1-f)*Tl[:3,3]+f*Th[:3,3]);Ta[2,3]=max(Ta[2,3],Tl[2,3]+.10)
    qa=self._choose_ik('right',Ta,lift[-1],'right_handover')
    if qa is not None:Tu,qu,upright_variant=Ta,qa,variant;break
  if qu is None:return None,{'fail':'ik_right_upright'}
  relR=np.linalg.inv(Tg)@cube; tube_h=Th@relR
  # Mouth (+tube z) stays up. Left fingers approach horizontally below the right.
  az=math.radians(u(-92,-83));tilt=math.radians(u(6.8,7.0))
  zl=np.array([math.cos(az)*math.cos(tilt),math.sin(az)*math.cos(tilt),-math.sin(tilt)])
  Rleft=self._tool_R(zl,np.array([0.,0.,1.]))
  gap=u(*c['grip_height_gap']);Pl=tube_h[:3,3]+c['left_depth']*zl;Pl[2]=Ph[2]-gap
  Tlh=pose(Rleft,Pl);Tlp=Tlh.copy();Tlp[:3,3]-=.085*zl
  azpre=math.radians(-62);tpre=math.radians(15)
  Tlp[:3,:3]=self._tool_R(np.array([math.cos(azpre)*math.cos(tpre),math.sin(azpre)*math.cos(tpre),-math.sin(tpre)]),np.array([0.,0.,1.]))
  qlh=self._choose_ik('left',Tlh,SEEDS['left_handover'],'left_handover')
  if qlh is None:return None,{'fail':'ik_left_handover'}
  lpre=self.ik_line('left',Tlh,Tlp,qlh,step=.01)
  if lpre is None:return None,{'fail':'ik_left_pre'}
  Tw=self.fk('left',SEEDS['left_wait']);Tw[:3,3]=[u(.49,.55),u(.21,.26),tz+u(.20,.25)]
  qw=self._choose_ik('left',Tw,SEEDS['left_wait'],'left_wait')
  if qw is None:return None,{'fail':'ik_left_wait'}
  # Candidate holes: near the world -y side, centred in x, matching the real demos.
  hs=np.c_[self.geometry['holes'],np.zeros(40),np.ones(40)]@rack.T
  dx=np.abs(hs[:,0]-rack[0,3]);cand=np.flatnonzero(dx<=np.partition(dx,7)[7]+1e-7)
  cand=cand[np.argsort(hs[cand,1])]
  cand=cand[2:6] if abs(rack[1,0])>.7 else cand[:2]
  hole=int(g.choice(cand))
  relL=np.linalg.inv(Tlh)@tube_h
  tube_p=tube_h.copy();tube_p[:3,3]=hs[hole,:3];tube_p[2,3]=tz+c['release_bottom']+.10351046
  place_yaw=u(-77,-75);place_variant=0;place_up=None;place_fail='ik_left_place'
  original_tube=tube_p.copy()
  # A vertical tube may yaw during the high transfer. Try this only if the
  # original fixed-orientation insertion path cannot stay on the wrist branch.
  candidates=[(place_yaw,0.)]+[(place_yaw,d) for d in [-20.,20.,-40.,40.]]
  candidates += [(a,d) for a in [-66.,-86.,-56.,-96.,-46.] for d in [0.,-20.,20.,-40.,40.]]
  for variant,(target_yaw,above_turn) in enumerate(candidates):
   tube_p=original_tube.copy();tube_p[:3,:3]=Rotation.from_euler('z',target_yaw-math.degrees(az),degrees=True).as_matrix()@tube_h[:3,:3]
   Tplace=tube_p@np.linalg.inv(relL)
   qplace=self._choose_ik('left',Tplace,SEEDS['left_release'],'left_release')
   if qplace is None:continue
   place_fail='ik_left_above';Tpa=Tplace.copy();Tpa[2,3]=max(Tlh[2,3]+.025,Tplace[2,3]+.12)
   if above_turn:
    tube_a=tube_p.copy();tube_a[2,3]+=Tpa[2,3]-Tplace[2,3]
    tube_a[:3,:3]=Rotation.from_euler('z',above_turn,degrees=True).as_matrix()@tube_p[:3,:3]
    Tpa=tube_a@np.linalg.inv(relL)
   place_up=self.ik_line('left',Tplace,Tpa,qplace,step=.008)
   if place_up is not None:place_variant=variant;break
  if place_up is None:return None,{'fail':place_fail,'hole':hole,'place':Tplace[:3,3].tolist()}
  Tret=Th.copy();Tret[:3,3]-=.06*zr
  retreat=self.ik_line('right',Th,Tret,qh,step=.01)
  if retreat is None:return None,{'fail':'ik_right_retreat'}
  Tend=Th.copy();Tend[:3,3]=[u(.43,.49),u(-.12,-.07),tz+u(.25,.29)]
  qend=self._choose_ik('right',Tend,retreat[-1],'right_handover')
  if qend is None:return None,{'fail':'ik_right_park'}
  Tfar=Tend.copy();Tfar[2,3]=Th[2,3]
  park1=self.ik_line('right',Tret,Tfar,retreat[-1],step=.008)
  if park1 is None:return None,{'fail':'ik_right_park_high'}
  park2=self.ik_line('right',Tfar,Tend,park1[-1],step=.008)
  if park2 is None:return None,{'fail':'ik_right_park_down'}
  park=park1+park2
  # Each arm has its own clock. Synchronize only the task-required dependencies.
  chunks={s:[] for s in ['left','right']};bounds={s:{} for s in chunks};lastq={s:q0[s].copy() for s in chunks};lastg={s:1. for s in chunks};clock={s:0 for s in chunks}
  def add(side,name,qs=None,n=1,opening=None):
   if qs is None and n==0:
    bounds[side][name]=[clock[side],clock[side]]
    return
   if qs is None:tr=np.repeat(lastq[side][None],n,0)
   else:tr=self.segment(side,[lastq[side]]+list(qs),n)
   gr=np.full(len(tr),lastg[side]) if opening is None else np.linspace(lastg[side],opening,len(tr)+1)[1:]
   chunks[side].append(np.c_[tr,gr]);bounds[side][name]=[clock[side],clock[side]+len(tr)];clock[side]+=len(tr);lastq[side]=tr[-1];lastg[side]=float(gr[-1])
  def wait(side,until,name):
   if until>clock[side]:add(side,name,n=until-clock[side])
  add('right','idle',n=ui(0,14));add('left','idle',n=ui(0,19))
  add('left','wait_pose',[qw],n=ui(55,85))
  correction=float(g.random());correction_type='none'
  requested=getattr(self.env,'_sl_layout',{}).get('correction_requested')
  if requested is not None:correction={'none':1.,'A':0.,'B':c['correction_probability']*.75}[requested]
  if correction<c['correction_probability']/2:
   Ta=Tp.copy();Ta[:3,3]+=u(.02,.05)*np.array([-axis[1],axis[0],0.]);qa=self._choose_ik('right',Ta,qp)
   if qa is None:return None,{'fail':'ik_correction_A'}
   add('right','approach_offset',[qa],n=ui(50,75));add('right','correction_pause',n=ui(3,8));add('right','correct',[qp],n=ui(8,15));correction_type='A'
  else:add('right','approach',[qp],n=ui(55,80))
  add('right','descend',list(reversed([qg]+qs_up[:-1])),n=ui(24,40),opening=u(.70,.99))
  add('right','close',n=ui(9,35),opening=0.);add('right','hold',n=ui(8,16))
  add('right','lift',lift,n=ui(15,25));add('right','upright',[qu],n=ui(15,30));upright_done=clock['right']
  add('right','present',[qh],n=ui(25,40));right_ready=clock['right']
  wait('left',upright_done+ui(0,40),'wait_right_upright')
  if c['correction_probability']/2<=correction<c['correction_probability']:
   Ta=Tlp.copy();Ta[2,3]+=u(.02,.04);qa=self._choose_ik('left',Ta,lpre[-1],'left_handover')
   if qa is None:return None,{'fail':'ik_correction_B'}
   add('left','approach_offset',[qa],n=ui(45,65),opening=u(.50,1.0));add('left','correction_pause',n=ui(3,8));add('left','correct',[lpre[-1]],n=ui(8,15));correction_type='B'
  else:add('left','approach_handover',[lpre[-1]],n=ui(50,75),opening=u(.50,1.))
  wait('left',right_ready,'wait_right_ready')
  add('left','reach_handover',list(reversed([qlh]+lpre[:-1])),n=ui(18,28))
  add('left','close',n=ui(9,25),opening=0.);wait('right',clock['left']+ui(1,32),'wait_left_close')
  add('right','open',n=ui(8,13),opening=u(.63,.80));opened=clock['right']
  add('right','withdraw',retreat,n=ui(14,22));handover_end=clock['right']
  add('right','park',park,n=ui(15,25))
  wait('left',max(clock['right'],opened+ui(31,50)),'wait_right_withdraw')
  add('left','transfer',[place_up[-1]],n=ui(35,55))
  add('left','insert',list(reversed([qplace]+place_up[:-1])),n=ui(35,65))
  add('left','open',n=ui(6,15),opening=u(.55,.90));add('left','settle',n=ui(18,35))
  wait('right',clock['left'],'end');wait('left',clock['right'],'end')
  act=np.c_[np.concatenate(chunks['left']),np.concatenate(chunks['right'])]
  meta={'T':len(act),'pickup_variant':pickup_variant,'place_variant':place_variant,'place_yaw':target_yaw,'place_above_turn':above_turn,'upright_variant':upright_variant,'upright_tcp':Tu[:3,3].tolist(),'bounds':bounds,'hole':hole,'hole_world':hs[hole,:3].tolist(),'correction':correction_type,
        'grasp_offset':offset,'grip_height_gap':gap,'right_handover':Ph.tolist(),'left_handover':Pl.tolist(),
        'release_tcp':Tplace[:3,3].tolist(),'release_tube':tube_p.tolist(),'rel_right':relR.tolist(),'rel_left':relL.tolist(),
        'handover_window':[bounds['left'].get('approach_handover',bounds['left'].get('approach_offset',[0]))[0],handover_end],
        'layout':getattr(self.env,'_sl_layout',{}),'max_planned_step':float(np.abs(np.diff(act[:,[0,1,2,3,4,5,7,8,9,10,11,12]],axis=0)).max())}
  if not 354<=len(act)<=561:return None,{'fail':'length','T':len(act)}
  if c['clearance']:
   cl=self.check_sl_clearance(act,meta,rack);meta['clearance']=cl
   if cl['fail']:return None,{'fail':'clearance','detail':cl,'T':len(act)}
  return act,meta

 def check_sl_clearance(self,act,m,rack,expected_aperture=True,margin=0.):
  if not hasattr(self,'_sl_clearance'):self._sl_clearance=ArmClearance()
  C=self._sl_clearance;qa=act.copy();B=m['bounds'];T=len(act)
  # The commands are zero while gripping; collision geometry uses the expected physical aperture.
  for s,o in [('left',0),('right',7)]:
   a,b=B[s]['close'][0],B[s]['open'][0]
   if expected_aperture:qa[a:b,o+6]=np.maximum(qa[a:b,o+6],.2364)
  poses=C.poses(qa);res={};fail=[]
  def put(name,d,k,thr):
   res[name]=[round(1000*d,2),int(k),round(1000*thr,2)]
   if d<thr+margin:fail.append(name)
  ha,hb=m['handover_window'];out=[k for k in range(T) if not ha<=k<hb]
  d,k=C.arm_arm(poses,out,.05);put('arm_arm_outside',d,k,.05)
  def pairs(left,right,steps,threshold):
   best,at=9.,-1
   for k in steps:
    cl=np.stack([C.centre(poses,n,k) for n in left]);cr=np.stack([C.centre(poses,n,k) for n in right]);rl=np.array([C.sph[n][1] for n in left]);rr=np.array([C.sph[n][1] for n in right])
    lb=np.linalg.norm(cl[:,None]-cr[None],axis=2)-rl[:,None]-rr[None];ii,jj=np.nonzero(lb<min(threshold+C.refine,best))
    if len(ii):
     d=min(float(cKDTree(C.world(poses,[left[i]],k)).query(C.world(poses,[right[j] for j in jj[ii==i]],k))[0].min()) for i in np.unique(ii))
    else:d=float(lb.min())
    if d<best:best,at=d,k
   return best,at
  lf=['left_'+n for n in FINGERS];rf=['right_'+n for n in FINGERS];ln=['left_'+n for n in ARM_LINKS if n not in FINGERS];rn=['right_'+n for n in ARM_LINKS if n not in FINGERS]
  for name,L,R,th in [('handover_nonfinger',ln,rn,.05),('handover_fingers',lf,rf,.015),('handover_left_finger',lf,rn,.015),('handover_right_finger',ln,rf,.015)]:
   d,k=pairs(L,R,range(ha,hb),th);put(name,d,k,th)
  tz=self.cfg['table_z'];centres=np.array([b['center'] for b in self.geometry['boxes']]);half=np.array([b['size'] for b in self.geometry['boxes']])/2
  def rackdist(P,k):
   p=(P-rack[:3,3])@rack[:3,:3];q=np.abs(p[:,None,:]-centres[None,:,:])-half[None,:,:]
   return (np.linalg.norm(np.maximum(q,0),axis=2)+np.minimum(np.max(q,axis=2),0)).min(axis=1)
  for s in ['left','right']:
   nf=[f'{s}_{n}' for n in ['link2','link3','link4','link5','link6','gripper_base']];f=[f'{s}_{n}' for n in FINGERS];alllinks=[f'{s}_{n}' for n in ARM_LINKS]
   near=range(B[s]['descend'][0],B[s]['lift'][1]) if s=='right' else []
   air=[k for k in range(T) if k not in near]
   d,k=C.min_over(poses,range(T),nf,lambda P,k:P[:,2]-tz,.05);put(s+'_table_nonfinger',d,k,.05)
   d,k=C.min_over(poses,air,f,lambda P,k:P[:,2]-tz,.03);put(s+'_table_finger_air',d,k,.03)
   if s=='right':
    d,k=C.min_over(poses,near,f,lambda P,k:P[:,2]-tz,.003);put(s+'_table_grasp',d,k,.003)
   for names,th,label in [(('link3','link4','link5','link6','gripper_base'),.05,'body'),(FINGERS,.03,'body_finger')]:
    d,k=C.arm_body(poses,s,range(T),names,th);put(s+'_'+label,d,k,th)
   near_rack=set(range(B['left']['insert'][0],T)) if s=='left' else set()
   if near_rack:
    d,k=C.min_over(poses,sorted(near_rack),[f'{s}_link{i}' for i in range(1,7)],rackdist,.03);put(s+'_rack_insert_arm',d,k,.03)
   for st,th,label in [([k for k in range(T) if k not in near_rack],.03,'rack_air'),(sorted(near_rack),.01,'rack_insert')]:
    if st:
     d,k=C.min_over(poses,st,alllinks,rackdist,th);put(s+'_'+label,d,k,th)
  return {'min':res,'fail':fail}
