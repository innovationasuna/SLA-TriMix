"""以已安装的 Coal BVH 计算碰撞三角网格间距，保留 URDF 中每个 collision 的变换。"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

class MeshPairDistance:
 def __init__(self,urdf):
  try:import coal as fcl
  except ImportError:import hppfcl as fcl
  self.fcl=fcl;self.Transform=getattr(fcl,'Transform3s',getattr(fcl,'Transform3f',None))
  loader=fcl.MeshLoader();self.parts={};self.request=fcl.DistanceRequest();self.cache={}
  root=ET.parse(urdf).getroot();base=Path(urdf).parent
  for link in root.findall('link'):
   parts=[]
   for col in link.findall('collision'):
    mesh=col.find('geometry/mesh')
    if mesh is None:continue
    fn=Path(mesh.get('filename').replace('package://',''));fn=fn if fn.is_absolute() else base/fn
    scale=np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
    shape=loader.load(str(fn),scale);T=np.eye(4);origin=col.find('origin')
    if origin is not None:
     T[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
     T[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
    parts.append((shape,T))
   if parts:self.parts[link.get('name')]=parts
 def distance(self,left,TL,right,TR):
  # Planned holds repeat exactly; cache the relative transform, never round the executed geometry.
  relative=np.linalg.inv(TL)@TR;key=(left,right,relative.tobytes())
  if key in self.cache:return self.cache[key]
  d=float('inf')
  for a,A in self.parts[left]:
   TA=TL@A;ta=self.Transform(TA[:3,:3],TA[:3,3])
   for b,B in self.parts[right]:
    TB=TR@B;tb=self.Transform(TB[:3,:3],TB[:3,3]);result=self.fcl.DistanceResult()
    d=min(d,float(self.fcl.distance(a,ta,b,tb,self.request,result)))
  if len(self.cache)>20000:self.cache.clear()
  self.cache[key]=d;return d
