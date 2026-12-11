"""从相同 URDF 计算单条机械臂 FK，避免数值 IK 内大量小张量 GPU 往返。"""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

class UrdfForwardKinematics:
 def __init__(self,urdf,robot_origin):
  root=ET.parse(urdf).getroot();parents={}
  for j in root.findall('joint'):
   o=j.find('origin');T=np.eye(4)
   if o is not None:
    T[:3,3]=np.fromstring(o.get('xyz','0 0 0'),sep=' ')
    T[:3,:3]=Rotation.from_euler('xyz',np.fromstring(o.get('rpy','0 0 0'),sep=' ')).as_matrix()
   ax=j.find('axis');axis=np.fromstring(ax.get('xyz','1 0 0') if ax is not None else '1 0 0',sep=' ')
   parents[j.find('child').get('link')]=(j.find('parent').get('link'),j.get('name'),j.get('type'),T,axis)
  self.chains={};self.origin=np.asarray(robot_origin)
  for side in ['left','right']:
   link=side+'_gripper_base';chain=[]
   while link in parents:
    parent,name,kind,T,axis=parents[link];chain.append((name,kind,T,axis));link=parent
   self.chains[side]=chain[::-1]
 def fk(self,side,q):
  values={side+'_joint'+str(i+1):v for i,v in enumerate(q)};T=np.eye(4)
  for name,kind,O,axis in self.chains[side]:
   T=T@O;v=values.get(name,0.)
   if v:
    J=np.eye(4)
    if kind in ['revolute','continuous']:J[:3,:3]=Rotation.from_rotvec(axis*v).as_matrix()
    elif kind=='prismatic':J[:3,3]=axis*v
    T=T@J
  T[:3,3]+=self.origin+.143*T[:3,2]
  T[:3,:3]=T[:3,:3]@np.diag([-1.,-1.,1.])
  return T
