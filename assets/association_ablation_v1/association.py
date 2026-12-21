import numpy as np
POLICY=dict(min_common_joints=8,max_match_cost=.75,min_margin=.25,min_separation=.25,min_segment_frames=16,min_segment_fraction=.5)
def frame_scale(x,v):
 lengths=[]
 for i,j in [(5,11),(6,12)]:
  for p in range(2):
   if v[p,i] and v[p,j]:lengths.append(np.linalg.norm(x[p,i]-x[p,j]))
 return float(np.median(lengths)) if lengths else 0.
def associate(x,v,counts):
 segments=[];current=[];ledger=[];previous=None;pv=None
 for t in range(len(x)):
  scale=frame_scale(x[t],v[t]);reason=None;mapping=[0,1];costs=None
  if counts[t]!=2:reason='body_count_not_two'
  elif scale<1e-6 or not np.isfinite(scale):reason='invalid_scale'
  elif min(v[t].sum(1))<POLICY['min_common_joints']:reason='too_few_points'
  else:
   centers=[]
   for p in range(2):
    mask=v[t,p,[5,6,11,12]]
    if mask.sum()<2:reason='too_few_torso_points';break
    centers.append(np.mean(x[t,p,[5,6,11,12]][mask],axis=0))
   if reason is None and np.linalg.norm(centers[0]-centers[1])/scale<POLICY['min_separation']:reason='people_too_close'
  if reason is None and previous is not None:
   scale=(scale+frame_scale(previous,pv))/2;C=np.full((2,2),np.inf)
   for i in range(2):
    for j in range(2):
     common=pv[i]&v[t,j]
     if common.sum()>=POLICY['min_common_joints']:C[i,j]=np.median(np.linalg.norm(previous[i,common]-x[t,j,common],axis=1))/scale
   costs=[float((C[0,0]+C[1,1])/2),float((C[0,1]+C[1,0])/2)]
   best=int(np.argmin(costs));chosen=[C[0,0],C[1,1]] if best==0 else [C[0,1],C[1,0]]
   if not np.isfinite(costs).all():reason='insufficient_assignment_evidence'
   elif max(chosen)>POLICY['max_match_cost']:reason='motion_gate'
   elif abs(costs[0]-costs[1])<POLICY['min_margin']:reason='ambiguous_assignment'
   else:mapping=[0,1] if best==0 else [1,0]
  ledger.append(dict(frame=t,mapping=mapping if reason is None else None,reason=reason,costs=[c if np.isfinite(c) else None for c in costs] if costs else None))
  if reason:
   if current:segments.append(current)
   current=[];previous=None;pv=None
  else:
   current.append((t,mapping));previous=x[t,mapping];pv=v[t,mapping]
 if current:segments.append(current)
 longest=max(segments,key=len) if segments else []
 accepted=len(longest)>=POLICY['min_segment_frames'] and len(longest)/len(x)>=POLICY['min_segment_fraction']
 return longest if accepted else [],dict(accepted=accepted,native_frames=len(x),longest_segment_frames=len(longest),retained_fraction=len(longest)/len(x),segment_count=len(segments),ledger=ledger,rejection=None if accepted else 'no_sufficient_contiguous_segment')

def encode(x,v,segment,mapping):
 # Exact same frame interval for raw and associated arms; never bridge breaks.
 frames=[t for t,_ in segment];x=x[frames].copy();v=v[frames].copy()
 if mapping:
  for k,(_,order) in enumerate(segment):x[k]=x[k,order];v[k]=v[k,order]
 joints=[5,7,9,6,8,10,11,13,15,12,14,16];index=np.rint(np.linspace(0,len(x)-1,32)).astype(int);xy=x[index][:,:,joints];mask=v[index][:,:,joints]
 a=np.concatenate([np.where(mask[...,None],xy,0),mask[...,None]],axis=-1).transpose(1,0,2,3).astype(np.float32)
 normalized=a.transpose(0,3,1,2).copy()
 for p in range(2):
  q=normalized[p];good=q[2]>0
  if good.sum()<32:raise ValueError('few_common_joint_points')
  q[:2]-=q[:2,good].mean(1)[:,None,None];scale=np.sqrt(np.mean(q[:2,good]**2))
  if not np.isfinite(scale) or scale<1e-6:raise ValueError('degenerate_common_pose')
  q[:2]/=scale;q[:2]*=good[None]
 return normalized,a
