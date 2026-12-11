"""真机对齐移液枪专家：配对姿态、零位起步、单次按压与逐步余量检查。"""
from __future__ import annotations
import json,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from robosynchallenge.tasks.table_rearrangement.real_aligned_expert import TableRealAlignedExpert,_u,_ui

REAL=json.loads(Path(__file__).with_name('real_poses.json').read_text())['episodes']
# button cap of assets/pipette_real (root frame, x along the axis towards the cap; visual = collision): top and centre
# of the cap along the axis, its half-height and radius, and the button travel (URDF limit)
PIP_CAP={'top':.0595,'centre':.05425,'half':.00525,'r':.0095,'travel':.0135}
PIP_DEFAULTS={'table_z':.825,'max_step':.05,'plan_limit_margin':None,'clearance':None,
 'rot_jitter':3.,'xy_jitter':.01,'fixed_ep':None,'grasp_z':[.001,.004],'grasp_pitch':[81.,89.],
 'grasp_x':[-.012,0.],
 # right fingertip height at the press: real 10/50/90% 17.6/19.3/20.7 cm above a 0.82 m table (0.5 cm lower here);
 # drawn above the height where the pipette tip would come within 1.5 cm of the table (about 17.5 cm)
 'R_height':[.165,.20],'pre_h':[.06,.10],'lift_h':[.33,.38],
 'contact_margin':None,'grasp_settle_y':.008,'press_depth':.012,'left_contact_bias':0.,
 # left retreat: the paired real retreat joint change (mostly j2), scaled so the fingertip rises by the real amount
 # clipped to L_lift (real 10/50/90%: 4.0/6.1/7.8 cm)
 'L_lift':[.04,.08],
 # right press pose: turns about the vertical to try (deg) and the cost of a turn (rad of j4+j6 mismatch per rad of turn)
 'press_yaw_tries':[0.,8.,-8.,15.,-15.],'press_yaw_cost':.5,
 # left press: the cap centre sits this far behind the closed fingertips' end face, along the fingers (m). Drawn from
 # the real demos with the left hand placed by the right-wrist image (21 demos, 10/50/90% 16/26/34 mm; forward
 # kinematics alone puts the left hand ~5 mm, up to 15 mm, too far forward), +-2 mm, clipped to 6-40 mm so the cap
 # centre stays under the fingers; L_tip_fixed sets it (comparison runs)
 'L_tip_contact':[.0047,.0157,.026,.025,.0337,.0302,.0251,.0227,.0252,.0309,.0314,.0474,.0289,.0297,.0273,.014,.0429,
  .0321,.0178,.0215,.0252],'L_tip_jitter':.002,'L_tip_clip':[.006,.04],'L_tip_fixed':None,
 # left-right fingertip horizontal distance at the press (the real 2.2-4.3 cm from kinematics carries the same
 # along-finger error, so the window is wider than it); the planner keeps press_dxy_margin inside it, since the press
 # feedback shifts the left hand by a few mm
 'press_dxy':[.012,.05],'press_dxy_margin':.002,
 'total_len':[326,493],'roll_tries':[0,8,-8,16,-16,24,-24],
 # left approach from above the press pose, and its clearance to the held pipette body (11-12: the left fingers swept
 # into the pipette side on a joint-space approach and turned it in the right hand)
 'L_above':[.04,.07],'pip_body_clearance':{'air_finger':.015,'air_nonfinger':.02,'press_finger':.005}}

def unit(v):
 v=np.asarray(v,float);return v/(np.linalg.norm(v)+1e-12)
def frame(x,z):
 z=unit(z);x=unit(x-np.dot(x,z)*z);return np.stack([x,np.cross(z,x),z],1)
def tf(R,p):
 T=np.eye(4);T[:3,:3]=R;T[:3,3]=p;return T

class PipRealAlignedExpert(TableRealAlignedExpert):
 def __init__(self,env,rng,cfg=None):
  super().__init__(env,rng,None);self.cfg={**PIP_DEFAULTS,**(cfg or {})}
 def fk(self,side,q):
  if not hasattr(self,'_numpy_fk'):
   from robosynchallenge.tasks.click_bell.arm_clearance import ArmClearance,ROBOT_ORIGIN
   from .kinematics import UrdfForwardKinematics
   if not hasattr(self,'_clr'):self._clr=ArmClearance(dense_gripper=.001)
   self._numpy_fk=UrdfForwardKinematics(self._clr.urdf,ROBOT_ORIGIN)
  return self._numpy_fk.fk(side,q)
 def ik_any(self,side,T,seeds):
  seeds=[np.asarray(q,float) for q in seeds]
  flips=[]
  for q in seeds:
   q=q.copy();q[3]=math.remainder(q[3]+math.pi,2*math.pi);q[4]=-q[4];q[5]=math.remainder(q[5]+math.pi,2*math.pi);flips.append(q)
  for q in seeds+flips:
   out=self.ik(side,T,q)
   if out is not None:return out
  return None
 def vpath(self,side,q,start,end,step=.01):
  qs=[]
  for f in np.linspace(0,1,max(2,int(np.linalg.norm(end-start)/step)+2))[1:]:
   q=self.reach(side,q,(1-f)*start+f*end)
   if q is None:return None
   qs.append(q)
  return qs
 def plan(self,p=None):
  self.last_clearance=None
  c,g=self.cfg,self.rng;U=lambda a,b:_u(g,a,b);I=lambda a,b:_ui(g,a,b)
  tz=c['table_z'];E=self.env;layout=getattr(E,'_pip',{})
  e=REAL[int(c['fixed_ep'] if c['fixed_ep'] is not None else g.integers(len(REAL)))]
  P=E.sim.get_articulation('pipette').get_local_pose(to_matrix=True)[0].cpu().numpy()
  H=E.sim.get_rigid_object('beaker1').get_local_pose(to_matrix=True)[0].cpu().numpy()
  qnow=E.robot.get_qpos()[0].cpu().numpy();q0={s:qnow[self.ids[s]].copy() for s in ['left','right']}
  up=np.array([0.,0.,1.]);Rg0=np.array(e['grasp']['right']['T'])[:3,:3]
  # Closed fingers contact the body 1--4 mm above the tabletop; pipe origin remains at the grip centre.
  pitch=math.radians(U(*c['grasp_pitch']));az=math.atan2(Rg0[1,2],Rg0[0,2])
  if c.get('tilt_along_axis',True):
   # tilt only along the pipette axis (the side closest to the real direction): a tilt across the closing direction drops
   # one open finger below the TCP and its outer corner hit the table (most 'grasp_finger_table' failures; as in table)
   ax=math.atan2(P[1,0],P[0,0]);az=min((ax,ax+math.pi),key=lambda t:abs(math.remainder(t-az,2*math.pi)))
  Rg=frame(P[:3,0],np.array([math.cos(pitch)*math.cos(az),math.cos(pitch)*math.sin(az),-math.sin(pitch)]))
  grip_x=U(*c['grasp_x']);Pg=P[:3,3].copy()+grip_x*P[:3,0];Pg[2]=tz+U(*c['grasp_z'])
  qg=self.ik_any('right',tf(Rg,Pg),[e['grasp']['right']['q']])
  if qg is None:return None,'R_ik_grasp'
  # The open jaws have a lower outer corner than the TCP when tilted. Raise only within the real 0--5 mm range.
  from robosynchallenge.tasks.click_bell.arm_clearance import ArmClearance
  if not hasattr(self,'_clr'):self._clr=ArmClearance(dense_gripper=.001)
  for _ in range(2):
   qa=np.zeros((1,14));qa[0,7:13]=qg;qa[0,13]=.77
   zmin=self._clr.world(self._clr.poses(qa),['right_link7','right_link8'],0)[:,2].min()
   dz=max(0.,tz+.0006-zmin)
   if not dz:break
   Pg[2]+=dz
   if Pg[2]>tz+.005:return None,'grasp_finger_table'
   qg=self.ik_any('right',tf(Rg,Pg),[qg])
   if qg is None:return None,'R_ik_grasp_clear'
  qprepath=self.vpath('right',qg,Pg,Pg+U(*c['pre_h'])*up)
  if not qprepath:return None,'R_reach_pre'
  qpre=qprepath[-1];qdown=qprepath[::-1][1:]+[qg]
  Plift=Pg.copy();Plift[2]=tz+U(*c['lift_h'])
  qlift=self.vpath('right',qg,Pg,Plift)
  if not qlift:return None,'R_reach_lift'
  # Preserve the paired real orientations. Object-in-hand transform follows the actual grasp geometry.
  Tr=np.array(e['press']['right']['T']);Tl=np.array(e['press']['left']['T'])
  RR=Tr[:3,:3];RL=Tl[:3,:3]
  j=Rotation.from_rotvec(unit(g.normal(size=3))*math.radians(U(0,c['rot_jitter']))).as_matrix()
  RR=j@RR;RL=j@RL
  local=np.linalg.inv(tf(Rg,Pg))@P
  # Measured V100 asymmetric jaw settling shifts the held body along its local y.
  local[:3,3]+=Rg.T@P[:3,1]*c['grasp_settle_y']
  # the pipette tilt and its tip height below the right fingertip do not depend on the turn about the vertical below:
  # check the tilt before any IK, and draw the press height only where the tip stays 1.5 cm above the table
  held0=tf(RR,np.zeros(3))@local
  if math.degrees(math.acos(np.clip(held0[2,0],-1,1)))>13:return None,'pip_tilt'
  hlo=max(c['R_height'][0],.015-(held0[:3,3]-.165*held0[:3,0])[2])
  if hlo>c['R_height'][1]:return None,'pip_tip_bottom_clearance'
  hz=U(hlo,c['R_height'][1]);pcap=lambda T:T[:3,3]+(PIP_CAP['top']-c['press_depth'])*T[:3,0]
  def press_pose(R):
   tip_rel=R@(local[:3,3]-.165*local[:3,0]);return np.array([H[0,3]-tip_rel[0],H[1,3]-tip_rel[1],tz+hz])
  Pr0=press_pose(RR);cap0=pcap(tf(RR,Pr0)@local)
  # Right press pose whose wrist (j4, j6) change from the lifted pose is closest to the paired real carry (the real
  # hand turns them 18/10 deg, median; a single IK from the paired real press pose gave 28/23, and the pipette yaw on
  # the table, wider than in the demos, has to be undone by the wrist). Try several IK seeds (the real press pose, the
  # lifted pose, the lifted pose plus the real carry change) and small turns of the press pose about the vertical (the
  # pipette stays over the beaker; each radian of turn costs press_yaw_cost radians of wrist mismatch).
  ref=np.asarray(qlift[-1]);qrp=np.asarray(e['press']['right']['q']);dreal=qrp-np.asarray(e['grasp']['right']['q'])
  seeds=[qrp,ref,ref+dreal];wrist=lambda q:abs(q[3]-ref[3]-dreal[3])+abs(q[5]-ref[5]-dreal[5])
  cands=[]
  for yaw in c['press_yaw_tries']:
   Ry=Rotation.from_euler('z',yaw,degrees=True).as_matrix()@RR;Pry=press_pose(Ry)
   sols=[q for q in (self.ik('right',tf(Ry,Pry),s) for s in seeds) if q is not None]
   if not sols:
    q=self.ik_any('right',tf(Ry,Pry),seeds[:2]);sols=[q] if q is not None else []
   cands+=[(wrist(q)+c['press_yaw_cost']*math.radians(abs(yaw)),yaw,Ry,Pry,q) for q in sols]
  if not cands:return None,'R_ik_press'
  why='R_ik_press'
  for _,yaw,Ry,Pry,qr in sorted(cands,key=lambda x:x[0]):
   Phigh=Pry.copy();Phigh[2]=Plift[2]
   qhigh=self.ik_any('right',tf(Ry,Phigh),[qr,qlift[-1]])
   if qhigh is None:why='R_ik_above_cup';continue
   rdown=self.ik_line('right',tf(Ry,Phigh),tf(Ry,Pry),qhigh,step=.01)
   if not rdown:why='R_descend_cup';continue
   break
  else:return None,why
  RR=Ry;Pr=Pry;press_yaw=yaw

  Pheld=tf(RR,Pr)@local;axis=Pheld[:3,0]
  if (Pheld[:3,3]-.165*axis)[2] < tz+.015:return None,'pip_tip_bottom_clearance'
  if math.degrees(math.acos(np.clip(axis[2],-1,1)))>13:return None,'pip_tilt'
  # Start at the real relative position; calibrate its vertical component to the actual cap contact surface.
  # (relative to the cap: a turned press pose moves the cap by a few mm, the left target follows it)
  cap=pcap(Pheld)
  delta=j@(Tl[:3,3]-Tr[:3,3]);delta[:2]+=g.uniform(-c['xy_jitter'],c['xy_jitter'],2);Pl=Pr0+delta+(cap-cap0)
  ql=None;press_path=None;contact_reasons=[];dl=(c['press_dxy'][0]+c['press_dxy_margin'],c['press_dxy'][1]-c['press_dxy_margin'])
  dtip=c['L_tip_fixed'] if c['L_tip_fixed'] is not None else float(np.clip(g.choice(c['L_tip_contact'])+U(-c['L_tip_jitter'],c['L_tip_jitter']),*c['L_tip_clip']))
  Pl0=Pl
  for roll in c['roll_tries']:
   Rl=Rotation.from_rotvec(axis*math.radians(roll)).as_matrix()@RL
   # keep the paired real orientation and sideways relation, slide along the fingers so the cap centre is dtip behind
   # the fingertip end face (the TCP)
   Pl=Pl0+Rl[:,2]*(float((cap-Pl0)@Rl[:,2])+dtip)
   qtrial=self.ik_any('left',tf(Rl,Pl),[e['press']['left']['q']])
   if qtrial is None:contact_reasons.append('initial_ik');continue
   # Surface-based cap alignment: locate the lower finger surface above the cap disc.
   adjusted=self.align_cap(qtrial,Rl,Pl,cap,axis)
   if adjusted is None:contact_reasons.append('contact_patch');continue
   # the vertical contact fit also moves the hand along its tilted fingers: slide once more and refit
   P2=adjusted+Rl[:,2]*(float((cap-adjusted)@Rl[:,2])+dtip);q2=self.ik_any('left',tf(Rl,P2),[qtrial])
   a2=self.align_cap(q2,Rl,P2,cap,axis) if q2 is not None else None
   if a2 is not None:adjusted=a2;qtrial=q2
   Pbot=adjusted
   dz=Pbot[2]-Pr[2];dxy=np.linalg.norm(Pbot[:2]-Pr[:2])
   if not (.028<=dz<=.085 and dl[0]<=dxy<=dl[1]):contact_reasons.append('height' if not .028<=dz<=.085 else 'horizontal');continue
   qt=self.ik_any('left',tf(Rl,Pbot),[qtrial])
   if qt is None:contact_reasons.append('aligned_ik');continue
   h=U(.025,.04)+c['press_depth'];Ptop=Pbot+h*up
   path=self.ik_line('left',tf(Rl,Pbot),tf(Rl,Ptop),qt,step=.006)
   if path is None:path=self.vpath('left',qt,Pbot,Ptop,step=.006)
   if path:
    ql=qt;RL=Rl;press_path=path[::-1][1:]+[qt];qtop=path[-1]
    nearidx=max(1,min(len(path)-1,int(round(c['press_depth']/h*len(path)))))
    qcontact=path[nearidx-1];air_path=path[::-1][1:len(path)-nearidx+1];down_path=path[:nearidx-1][::-1]+[qt]
    break
  if ql is None:return None,'L_press:'+','.join(sorted(set(contact_reasons)))
  dz=Pbot[2]-Pr[2];dxy=np.linalg.norm(Pbot[:2]-Pr[:2])
  if not (.028<=dz<=.085 and dl[0]<=dxy<=dl[1]):return None,f'paired_geometry:{dz:.4f}:{dxy:.4f}'
  qret=self.left_retreat(e,ql,Pheld)
  if isinstance(qret,str):return None,qret
  Pw=np.array([U(.40,.52),U(.20,.29),tz+U(.24,.30)])
  qw=self.reach('left',e['wait']['left']['q'],Pw)
  if qw is None:return None,'L_reach_wait'
  SR={};SL={};rep=lambda q,n:np.repeat(np.asarray(q)[None],n,0)
  delay=I(0,27);nd=I(10,25);nclose=I(8,58)
  SR['idle']=rep(q0['right'],delay)
  corr_draw=g.random();corr='A' if corr_draw<.1 else ('B' if corr_draw<.2 else None)
  pre_target=qpre
  if corr=='A':
   off=U(.02,.04)*g.choice([-1,1])*np.array([-P[1,0],P[0,0],0.])
   pre_target=self.reach('right',qpre,self.fk('right',qpre)[:3,3]+off)
   if pre_target is None:return None,'corrA_ik'
  SR['approach']=self.segment('right',[q0['right'],pre_target],max(35,I(45,129)-delay-nd))
  if corr=='A':
   SR['correction_hover']=rep(pre_target,I(3,8));SR['correction']=self.segment('right',[pre_target,qpre],I(8,15))
  SR['descend']=self.segment('right',[qpre]+qdown,nd)
  SR['close']=rep(qg,nclose);SR['hold']=rep(qg,4)
  SR['lift']=self.segment('right',[qg]+qlift,I(15,35))
  nrdown=I(15,30)
  SR['transfer']=self.segment('right',[qlift[-1],qhigh],max(30,I(77,139)-len(SR['lift'])-4-nrdown))
  SR['descend_cup']=self.segment('right',[qhigh]+rdown,nrdown)
  tarr=sum(map(len,SR.values()))
  SL['idle']=rep(q0['left'],I(0,30));SL['to_wait']=self.segment('left',[q0['left'],qw],I(35,65))
  nleftclose=I(7,40)
  wait_until=tarr+I(15,35)
  SL['wait']=rep(qw,max(0,wait_until-sum(map(len,SL.values()))-nleftclose))
  SL['close']=rep(qw,nleftclose)
  left_target=qtop;Ptgt=Ptop
  if corr=='B':
   off=U(.015,.03)*unit(np.array([*g.normal(size=2),0.]))
   Ptgt=Ptop+off;left_target=self.ik_any('left',tf(RL,Ptgt),[qtop])
   if left_target is None:return None,'corrB_ik'
  # come in above the press pose, then straight down onto it (a direct joint-space approach can sweep the fingers
  # into the side of the held pipette)
  Pabove=Ptgt+U(*c['L_above'])*up
  qabove=self.ik_any('left',tf(RL,Pabove),[left_target])
  if qabove is None:return None,'L_ik_above_top'
  down=self.ik_line('left',tf(RL,Pabove),tf(RL,Ptgt),qabove,step=.006)
  if down is None:down=self.vpath('left',qabove,Pabove,Ptgt,.006)
  if not down:return None,'L_approach_down'
  SL['approach']=self.segment('left',[qw,qabove],I(35,55))
  SL['approach_down']=self.segment('left',[qabove]+list(down[:-1])+[left_target],I(8,14))
  if corr=='B':
   SL['correction_hover']=rep(left_target,I(3,8));SL['correction']=self.segment('left',[left_target,qtop],I(8,15))
  SL['align']=self.segment('left',[qtop]+air_path,I(25,60))
  SL['press']=self.segment('left',[qcontact]+down_path,I(19,42))
  SL['hold']=rep(ql,I(6,28))
  SL['retreat']=self.segment('left',[ql]+qret,I(8,40))
  bounds={};arms={}
  for side,parts in [('right',SR),('left',SL)]:
   n=0;bounds[side]={}
   for name,q in parts.items():bounds[side][name]=[n,n+len(q)];n+=len(q)
   arms[side]=np.concatenate(list(parts.values()))
  T=max(map(len,arms.values()))
  if not c['total_len'][0]<=T<=c['total_len'][1]:return None,f'length:{T}'
  act=np.zeros((T,14),np.float32)
  for side,o in [('left',0),('right',7)]:
   arm=arms[side];act[:len(arm),o:o+6]=arm;act[len(arm):,o:o+6]=arm[-1]
   act[:,o+6]=1.;a,b=bounds[side]['close']
   pre=U(.58,.77) if side=='right' else 1.
   if side=='right':act[max(0,a-10):a,o+6]=np.linspace(1.,pre,min(10,a)+1)[1:]
   act[a:b,o+6]=np.linspace(pre,0,b-a+1)[1:];act[b:,o+6]=0.
  if np.abs(np.diff(act[:,[0,1,2,3,4,5,7,8,9,10,11,12]],axis=0)).max()>.055:return None,'joint_step'
  meta={'expert_config':dict(c),'retreat':getattr(self,'_retreat_info',None),'left_command_closed':bool(np.all(act[bounds['left']['close'][1]:,6]==0.)),'T':T,'bounds':bounds,'source_ep':e['ep'],'correction':corr,'layout':layout,'right_arrive':tarr,'geo':{'grasp':Pg.tolist(),'right_press':Pr.tolist(),'left_press':Pbot.tolist(),'cap_pressed':cap.tolist(),'pip_held':Pheld.tolist(),'dz':dz,'dxy':dxy,'roll':roll,'press_yaw':press_yaw,'tip_contact':dtip},'params':{'press_depth':c['press_depth'],'grasp_x':grip_x,'grip_to_cap':PIP_CAP['top']-grip_x}}
  if c['clearance']:
   clr=self.check_clearance(act,meta,H);meta['clearance']=clr
   self.last_clearance=clr
   if clr['fail']:return None,'clear:'+','.join(clr['fail'])
  return act,meta
 def left_retreat(self,e,ql,held):
  """After the press the real left hand mostly turns j2 (median 6.8 deg; j3, j6 about 1 deg), so the tool tilts and the
  fingertip rises 4--8 cm; a straight vertical lift at a fixed orientation turns j3/j4/j6 instead. Apply the paired real
  retreat joint change to the press pose, scaled so the fingertip rises by that episode's rise clipped to L_lift. If
  that leaves a joint limit or the fingers within 3 cm of the cap (the acceptance 'left_clear'), raise it to the top
  of L_lift, then try up to 5 other real retreats. Returns the end pose (one waypoint) or a failure reason."""
  c,g=self.cfg,self.rng;lo,hi=c['L_lift']
  others=[i for i,x in enumerate(REAL) if x.get('retreat') and x is not e]
  cands=([e] if e.get('retreat') else [])+[REAL[int(i)] for i in g.choice(others,5,replace=False)]
  lim=self.env.robot.body_data.qpos_limits[0,self.ids['left']].cpu().numpy();z0=self.fk('left',ql)[2,3]
  axis=held[:3,0];cap=held[:3,3]+PIP_CAP['centre']*axis;why='L_retreat_rise'
  for x in cands:
   dq=np.asarray(x['retreat']['left']['dq'],float);base=float(np.clip(x['retreat']['left']['rise'],lo,hi))
   for goal in sorted({base,hi}):
    s=1.;ok=True
    for _ in range(4):
     rise=self.fk('left',ql+s*dq)[2,3]-z0
     if rise<1e-3:ok=False;break
     s=float(np.clip(s*goal/rise,.5,2.))
    qend=ql+s*dq;rise=self.fk('left',qend)[2,3]-z0
    if not ok or not lo-.005<=rise<=hi+.005:why='L_retreat_rise';continue
    out=np.flatnonzero((qend<lim[:,0])|(qend>lim[:,1]))
    if len(out):why=f'L_retreat_limit:j{out[0]+1}';break
    a=np.zeros((1,14));a[0,:6]=qend;pts=self._clr.world(self._clr.poses(a),['left_link7','left_link8'],0)
    d=pts-cap;along=d@axis;rad=np.linalg.norm(d-along[:,None]*axis,axis=1)
    if np.hypot(np.maximum(abs(along)-PIP_CAP['half'],0),np.maximum(rad-PIP_CAP['r'],0)).min()<.033:why='L_retreat_clear';continue
    self._retreat_info={'source_ep':x['ep'],'scale':s,'rise':float(rise),'goal':goal}
    return [qend]
  return why
 def align_cap(self,q,RL,Pl,cap,axis):
  from robosynchallenge.tasks.click_bell.arm_clearance import ArmClearance
  if not hasattr(self,'_clr'):self._clr=ArmClearance(dense_gripper=.001)
  a=np.zeros((1,14));a[0,:6]=q
  pts=self._clr.world(self._clr.poses(a),['left_link7','left_link8'],0)
  # Keep the cap centre inside the finger footprint, rather than pressing with
  # a fragile edge contact. Project along the pipette axis, including tilt.
  from scipy.spatial import ConvexHull
  basis=frame(np.array([1.,0.,0.]),axis)[:,:2]
  hull=ConvexHull(pts@basis);eq=hull.equations;cap2=cap@basis;shift=np.zeros(3)
  for _ in range(24):
   margin=self.cfg['contact_margin']
   violation=eq[:,:2]@(cap2-shift@basis)+eq[:,2]+(margin or 0.)
   if margin is None:violation[:]=-1.
   i=int(np.argmax(violation))
   if violation[i]>0:
    shift[:2]+=np.linalg.solve(basis[:2,:].T,eq[i,:2]*violation[i])
   if np.linalg.norm(shift[:2])>.015:return None
   dv=pts+shift-cap;ax=dv@axis
   rad=np.linalg.norm(dv-ax[:,None]*axis,axis=1);sel=rad<.008
   if sel.sum()<3:return None
   err=float(ax[sel].min())
   if abs(err)<.0003 and violation.max()<.0003:break
   shift[2]-=.7*err/max(axis[2],.5)
  if abs(err)>.001:return None
  out=Pl+shift;out[2]+=self.cfg['left_contact_bias']
  return out
 def raw_poses(self,raw):
  import torch
  from robosynchallenge.tasks.click_bell.arm_clearance import ROBOT_ORIGIN
  C=self._clr;names=raw['names'];a=np.asarray(raw['q'])
  q=torch.as_tensor(np.stack([a[:,names.index(n)] for n in C.jn],1),dtype=torch.float32)
  fk=C.chain.forward_kinematics(q);poses={}
  for n in C.pts['dense']:
   M=fk[n].get_matrix().numpy().astype(float);M[:,:3,3]+=ROBOT_ORIGIN;poses[n]=M
  return poses
 def check_clearance(self,act,meta,H,raw=None):
  from scipy.spatial import cKDTree
  import time,os
  t0=time.time()
  def timing(name):
   if os.environ.get('PIP_PROFILE'):print('CLEAR_PROFILE',name,round(time.time()-t0,3),flush=True)
  from robosynchallenge.tasks.click_bell.arm_clearance import ArmClearance,ARM_LINKS,FINGERS,ConvexBody
  import trimesh
  from embodichain.data.dataset import get_data_path
  if not hasattr(self,'_clr'):self._clr=ArmClearance(dense_gripper=.001)
  C=self._clr;T=len(act);b=meta['bounds'];cfg=self.cfg['clearance'];tz=self.cfg['table_z']
  geom=act.copy();close=b['right']['close'][0]
  geom[close:,13]=np.maximum(geom[close:,13],.382) # held width, not the zero closing command
  poses=self.raw_poses(raw) if raw else C.poses(geom);left=[f'left_{n}' for n in ARM_LINKS];right=[f'right_{n}' for n in ARM_LINKS]
  tcp={s:poses[s+'_gripper_base'][:,:3,3]+.143*poses[s+'_gripper_base'][:,:3,2] for s in ['left','right']}
  near=np.flatnonzero(np.linalg.norm(tcp['left']-tcp['right'],axis=1)<.12)
  w0=int(near[0]) if len(near) else T
  w1=T;held=np.array(meta['geo']['pip_held']);cap=held[:3,3]+PIP_CAP['centre']*held[:3,0];axis=held[:3,0]
  def cap_dist(points):
   d=points-cap;along=d@axis;rad=np.linalg.norm(d-along[:,None]*axis,axis=1)
   return np.hypot(np.maximum(abs(along)-PIP_CAP['half'],0),np.maximum(rad-PIP_CAP['r'],0))
  for k in range(b['left']['retreat'][0],T):
   if cap_dist(C.world(poses,['left_link7','left_link8'],k)).min()>=.03:w1=k;break
  minima={};fails=[]
  def put(key,d,k,limit):
   minima[key]={'m':float(d),'step':int(k),'threshold':float(limit)}
   if d<limit:fails.append(key)
  timing('setup')
  outside=list(range(w0))+list(range(w1,T));inside=list(range(w0,w1))
  if outside:
   d,k=C.arm_arm(poses,outside,.05);put('arm_arm_outside',d,k,.05)
  timing('outside')
  best={'press_finger':(9.,-1),'press_nonfinger':(9.,-1)}
  local_boxes={n:((C.pts['dense'][n].min(0)+C.pts['dense'][n].max(0))/2,(C.pts['dense'][n].max(0)-C.pts['dense'][n].min(0))/2) for n in left+right}
  from .mesh_clearance import MeshPairDistance
  if not hasattr(self,'_mesh_distance'):self._mesh_distance=MeshPairDistance(C.urdf)
  for k in inside:
   boxes={}
   for n,(center,half) in local_boxes.items():
    mat=poses[n][k];ctr=mat[:3,:3]@center+mat[:3,3];rad=abs(mat[:3,:3])@half;boxes[n]=(ctr-rad,ctr+rad)
   centers={n:C.centre(poses,n,k) for n in left+right};pts={};trees={}
   for ln in left:
    for rn in right:
     key='press_finger' if ln.split('_',1)[1] in FINGERS or rn.split('_',1)[1] in FINGERS else 'press_nonfinger'
     lb=np.linalg.norm(centers[ln]-centers[rn])-C.sph[ln][1]-C.sph[rn][1]
     lo1,hi1=boxes[ln];lo2,hi2=boxes[rn]
     lb=max(lb,float(np.linalg.norm(np.maximum(np.maximum(lo1-hi2,lo2-hi1),0))))
     if lb>=best[key][0]:continue
     d=self._mesh_distance.distance(ln,poses[ln][k],rn,poses[rn][k])
     if d<best[key][0]:best[key]=(d,k)
  for key,limit in [('press_finger',.005),('press_nonfinger',.02)]:put(key,*best[key],limit)
  timing('inside')
  # left arm vs the held pipette body (convex hull of its collision parts; the button is the press target and is left
  # out): clear by air_* until the press starts, fingers by press_finger from then on
  if not hasattr(self,'_pip_body'):
   v=np.asarray(trimesh.load(get_data_path('assets/pipette_real/meshes/body_acd.obj'),force='mesh').vertices)
   self._pip_body=ConvexBody(v)
  pb=self._pip_body.place(held,1.);pc=self.cfg['pip_body_clearance'];bl=b['left']
  lf=['left_link7','left_link8'];lnf=[f'left_{n}' for n in ['link2','link3','link4','link5','link6','gripper_base']]
  air=range(bl['approach'][0],bl['press'][0]);pr=range(bl['press'][0],T)
  for name,steps,links,th in [('left_pipette_air_finger',air,lf,pc['air_finger']),('left_pipette_air_nonfinger',air,lnf,pc['air_nonfinger']),
                              ('left_pipette_press_finger',pr,lf,pc['press_finger'])]:
   if len(steps):d,k=C.min_over(poses,steps,links,lambda P,k:pb.dist(P),th);put(name,d,k,th)
  timing('pipette_body')
  if not hasattr(self,'_beaker_body'):
   v=np.asarray(trimesh.load(get_data_path('assets/Beaker/beaker.ply'),force='mesh').vertices)*[1.33,1.33,1.5]
   self._beaker_body=ConvexBody(v)
  cup=self._beaker_body.place(H,1.);timing('beaker_init')
  for side in ['left','right']:
   fingers=[f'{side}_link7',f'{side}_link8'];nf=[f'{side}_{n}' for n in ['link2','link3','link4','link5','link6','gripper_base']]
   d,k=C.min_over(poses,range(T),nf,lambda P,k:P[:,2]-tz,.05);put(side+'_table_nonfinger',d,k,.05)
   close_steps=range(b['right']['descend'][0],b['right']['lift'][1]) if side=='right' else []
   near_set=set(close_steps);air=[k for k in range(T) if k not in near_set]
   for name,steps,th in [('near',close_steps,0.),('air',air,.03)]:
    if len(steps):d,k=C.min_over(poses,steps,fingers,lambda P,k:P[:,2]-tz,th);put(side+'_table_finger_'+name,d,k,th)
   for links,name,th in [(nf[1:],'nonfinger',.05),(fingers,'finger',.03)]:
    d,k=C.arm_body(poses,side,range(T),[n.split('_',1)[1] for n in links],th);put(side+'_base_'+name,d,k,th)
   parts=[f'{side}_{n}' for n in ARM_LINKS]
   timing(side+'_table_base')
   for name,steps,th in [('air',range(0,w0),.03),('press',range(w0,T),.015)]:
    if len(steps):d,k=C.min_over(poses,steps,parts,lambda P,k:cup.dist(P),th);put(side+'_beaker_'+name,d,k,th)
   timing(side+'_cup')
  return {'min':minima,'fail':fails,'press_window':[w0,w1],'press_method':'Coal collision-mesh BVH distance','other_surface_spacing_m':.001}
