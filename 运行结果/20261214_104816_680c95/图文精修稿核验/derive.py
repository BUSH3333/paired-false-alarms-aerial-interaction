"""从完整复测推理记录复算图和公式中的例子。"""
from pathlib import Path
import numpy as np
import json,sys
kit=Path(sys.argv[1])/'论文数据复现包'
run=Path(sys.argv[2]);out=Path(sys.argv[3])
assets=kit/'assets'
sys.path[:0]=[str(assets/q) for q in ('interaction_temporal_v1','action_geometry_v1','core_validation_v1')]
import run as model
from features import part_series
D=np.load(run/'work/fresh_evaluation.npz');src=np.load(run/'work/evaluation.npz')
cases=json.loads((run/'审稿修订补算.json').read_text('utf-8'))['案例']
j,=np.where(D['names']==cases[1]['原档'])[0]
clip=src['x'][j]
s=part_series(clip)
z=s[:3,10]
c=float(z[1]-(z[0]+z[2])*.5)
fs={label:v[None] for label,v in zip(['geom','part','series'],model.describe(clip))}
with np.load(assets/'interaction_temporal_v1/run/model561.npz') as weights:
    g=model.predict(fs,weights)['old_part_time'][0]
p=D['joint_id'][2,j];logits=np.log(p.clip(1e-20))+4*g
u=model.prob(logits.reshape(1,-1))[0]
np.testing.assert_allclose(u,D['561_old_part_time'][2,j],rtol=1e-5,atol=1e-7)
assert int(u.argmax())==2
pred=D['561_old_part_time'].argmax(-1);y=D['y'];normal=y>=2
cms=[np.bincount(6*y+t,minlength=36).reshape(6,6) for t in pred]
f1=np.stack([2*np.diag(m)/(m.sum(0)+m.sum(1)) for m in cms])
assert (cms[0][5,5],cms[0][:,5].sum(),cms[0][5].sum())==(22,29,35)
costs={};groups={}
for key in ['legacy_core','ctrgcn','335_old','561_old_part_time','561_old_part_time_only']:
    alert=D[key].argmax(-1)<2
    costs[key]=[alert[:,normal].sum(1).tolist(),(~alert[:,~normal]).sum(1).tolist()]
    groups[key]=[int(alert[:,normal&mask].sum()) for mask in (D['q']<.5,D['q']>=.5)]
assert groups['legacy_core']==[14,23] and groups['ctrgcn']==[29,28]
assert costs['561_old_part_time_only']==[[26],[15]]
assert costs['561_old_part_time']==[[11,5,9],[23,23,28]]
res={'P092':{'文件':str(src['names'][j]),'位置1-3原帧':(src['time'][j,:3]+1).astype(int).tolist(),'z':z.tolist(),'c':c,'p':p.tolist(),'g':g.tolist(),'融合前对数得分':logits.tolist(),'u':u.tolist()},'类别F1':f1.tolist(),'宏F1':f1.mean(1).tolist(),'片段误报与漏检_逐种子':costs,'低组及较高组误报':groups}
(out/'算例依据.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf8')
print(res['P092']);print(f1.mean(1));print(groups)

