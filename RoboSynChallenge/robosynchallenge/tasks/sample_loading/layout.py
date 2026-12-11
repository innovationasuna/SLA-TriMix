"""Placement and per-cell accounting for the SampleLoading collection config."""
from __future__ import annotations
import json,os
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation


def _inside(xy,poly):
 if isinstance(poly,dict):
  if poly['type']=='MultiPolygon':return any(_inside(xy,{'type':'Polygon','coordinates':p}) for p in poly['coordinates'])
  rings=poly['coordinates']
  return _inside(xy,rings[0]) and not any(_inside(xy,r) for r in rings[1:])
 p=np.asarray(poly);x,y=xy;a=p;b=np.roll(p,-1,axis=0)
 return bool(np.count_nonzero(((a[:,1]>y)!=(b[:,1]>y)) & (x<(b[:,0]-a[:,0])*(y-a[:,1])/(b[:,1]-a[:,1]+1e-30)+a[:,0]))%2)


def _point(g,poly):
 if isinstance(poly,dict):
  rings=poly['coordinates'] if poly['type']=='Polygon' else [ring for pg in poly['coordinates'] for ring in pg]
  p=np.concatenate([np.asarray(r) for r in rings])
 else:p=np.asarray(poly)
 lo=p.min(0);hi=p.max(0)
 for _ in range(10000):
  xy=g.uniform(lo,hi)
  if _inside(xy,poly):return xy
 raise RuntimeError('Cannot sample nonempty placement cell')


def _segment_distance(a,b,c,d):
 def cross(u,v):return u[0]*v[1]-u[1]*v[0]
 def point(p,u,v):
  t=np.clip(np.dot(p-u,v-u)/max(np.dot(v-u,v-u),1e-15),0,1)
  return float(np.linalg.norm(p-u-t*(v-u)))
 den=cross(b-a,d-c)
 if abs(den)>1e-12:
  t=cross(c-a,d-c)/den;u=cross(c-a,b-a)/den
  if 0<=t<=1 and 0<=u<=1:return 0.
 return min(point(a,c,d),point(b,c,d),point(c,a,b),point(d,a,b))


def tube_rack_clearance(tp,ty,rp,ry):
 """Planar distance from the tube axis segment to the rack footprint (m)."""
 th=np.radians(ty);axis=np.array([np.cos(th),np.sin(th)])*.103511
 a=np.asarray(tp)-axis;b=np.asarray(tp)+axis;th=np.radians(ry)
 R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
 poly=np.array([[-.132,-.0531],[.132,-.0531],[.132,.0531],[-.132,.0531]])@R.T+rp
 if _inside(a,poly) or _inside(b,poly):return 0.
 return min(_segment_distance(a,b,c,d) for c,d in zip(poly,np.roll(poly,-1,axis=0)))


def place(env,env_ids,region_file,table_z=.825,min_gap=.065):
 if not hasattr(env,'_sl_layout_rng'):env._sl_layout_rng=np.random.default_rng(env.cfg.seed)
 g=env._sl_layout_rng;region=json.loads(Path(region_file).read_text())
 allowed=[int(i) for i in os.environ.get('SL_CELLS','0,1,2,3,4,5,6,7,8').split(',')]
 if 'SL_CELL' in os.environ:allowed=[int(os.environ['SL_CELL'])]
 counts={u:np.zeros(9,dtype=int) for u in ['tube','rack']};yaw_counts=np.zeros(2,dtype=int);correction_counts={'none':0,'A':0,'B':0}
 ledger=os.environ.get('SL_LEDGER')
 if ledger:
  lines=[line for f in Path(ledger).parent.glob('*.jsonl') for line in f.read_text().splitlines()]
  for line in lines:
   try:r=json.loads(line)
   except json.JSONDecodeError:continue
   if r.get('saved'):
    lay=r.get('meta',{}).get('layout',{})
    if 'rack_yaw' in lay:yaw_counts[int(abs(float(lay['rack_yaw']))>45)]+=1
    correction_counts[r.get('meta',{}).get('correction','none')]+=1
    for u in counts:
     if u+'_cell' in lay:counts[u][lay[u+'_cell']]+=1
 cells={u:int(g.choice([i for i in allowed if counts[u][i]==counts[u][allowed].min()])) for u in counts}
 # Optional finite trial schedule keeps both marginals exact across independent workers.
 schedule=os.environ.get('SL_LAYOUT_PLAN');schedule_index=None;scheduled_yaw=None
 if schedule:
  pairs=json.loads(Path(schedule).read_text())
  if not pairs or any(len(p) not in (2,3) or any(int(i)!=i or not 0<=i<9 for i in p[:2]) or (len(p)==3 and p[2] not in (0,1)) for p in pairs):raise ValueError('SL_LAYOUT_PLAN requires two cell ids in [0,8] and an optional yaw class 0/1')
  schedule_index=int(counts['tube'].sum())%len(pairs)
  cells=dict(zip(['tube','rack'],map(int,pairs[schedule_index][:2])))
  if len(pairs[schedule_index])==3:scheduled_yaw=int(pairs[schedule_index][2])
 yb=int(g.choice(np.flatnonzero(yaw_counts==yaw_counts.min()))) if scheduled_yaw is None else scheduled_yaw
 for redraw in range(200):
  tp=_point(g,region['tube_cells'][cells['tube']]);rp=_point(g,region['rack_cells'][cells['rack']])
  ty=float(g.uniform(-10,10));ry=float(g.uniform(-10,10)+90*yb)
  gap=tube_rack_clearance(tp,ty,rp,ry)
  if gap>=min_gap:break
 if gap<min_gap:
  env._sl_layout={'tube_cell':cells['tube'],'rack_cell':cells['rack'],'valid':False,'fail':'initial_tube_rack_clearance','layout_redraws':200,'initial_axis_rack_m':gap}
  return
 weights={'none':.8,'A':.1,'B':.1};rate={k:correction_counts[k]/v for k,v in weights.items()};requested=str(g.choice([k for k,v in rate.items() if abs(v-min(rate.values()))<1e-8]))
 for uid,xy,yaw,z in [('cube',tp,ty,table_z+.011822),('rack',rp,ry,table_z)]:
  T=np.eye(4);T[:3,3]=[*xy,z];T[:3,:3]=Rotation.from_euler('z',yaw,degrees=True).as_matrix()
  if uid=='cube':T[:3,:3]=T[:3,:3]@Rotation.from_euler('y',90,degrees=True).as_matrix()
  obj=env.sim.get_rigid_object(uid);obj.set_local_pose(torch.as_tensor(T,dtype=torch.float32,device=env.device)[None],env_ids=env_ids);obj.clear_dynamics(env_ids=env_ids)
 mass=float(g.uniform(.020,.040));env.sim.get_rigid_object('cube').set_mass(torch.tensor([mass],device=env.device))
 env.sim.update(step=20)
 env._sl_layout={'tube_cell':cells['tube'],'rack_cell':cells['rack'],'tube_xy':tp.tolist(),'rack_xy':rp.tolist(),'tube_yaw':ty,'rack_yaw':ry,'tube_mass_kg':mass,'correction_requested':requested,'valid':True,'layout_redraws':redraw,'initial_axis_rack_m':gap,'min_gap':min_gap,'schedule_index':schedule_index}
