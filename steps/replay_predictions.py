from pathlib import Path
import os, sys, tempfile, hashlib, json
import numpy as np
from collections import Counter
KIT = Path(__file__).resolve().parents[1]
ROOT = KIT / 'assets'
BASE = ROOT / 'core_validation_v1'
OUT = Path(os.environ['PAPER_RUN_DIR'])
TEMP = OUT / 'work'
TEMP.mkdir(exist_ok=True)
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

import csv
import warnings
sys.path[:0]=[str(ROOT/'interaction_temporal_v1'),str(ROOT/'action_geometry_v1'),str(BASE),str(KIT/'fusion_review'),str(ROOT/'push_recovery_v1')]
import run as fusion
from experiment import JointID
import torch, train, evaluate, specialist
from evaluate_fusion import performance, mix, paired, choose, FIELDS
from compare_archived import CORE
torch.set_num_threads(2)
seeds=(17,42,2026)
tem=ROOT/'interaction_temporal_v1/run'
body=ROOT/'action_geometry_v1'
corelock=read(BASE/'EVALUATION_FREEZE.json')
weights=corelock['weights_sha256']
print('weights keys',list(weights)[:4],flush=True)
report={'roles':{},'appendix':{},'archived_max_probability_error':{},'model_parameter_counts':{},'weight_sha256':{}}
prior=read(KIT/'fusion_review/algorithm_comparison.json')
cal=ROOT/'push_recovery_v1/run'
def checkpoint(key,seed,tensors):
    folder=(body if key=='joint_id' else BASE)/'runs'/f'{key}_{seed}'
    net=JointID() if key=='joint_id' else evaluate.create(key)
    h=sha(folder/'best.pt')
    expected=(read(body/'SELECTION_FREEZE.json')['files'][f'runs/joint_id_{seed}/best.pt'] if key=='joint_id' else weights[f'{key}_{seed}'])
    assert h==expected
    report['weight_sha256'][f'{key}_{seed}']=h
    report['model_parameter_counts'][key]=sum(p.numel() for p in net.parameters())
    net.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True)['state_dict'])
    return train.predict(net,tensors)
def check(tag,a,b):
    if a.ndim!=b.ndim:
        a,b=a.reshape(b.shape),b
    np.testing.assert_array_equal(a.argmax(-1),b.argmax(-1))
    diff=float(np.max(np.abs(a-b)))
    np.testing.assert_allclose(a,b,atol=1e-6,rtol=1e-5)
    report['archived_max_probability_error'][tag]=diff
for role in ['evaluation','external_ntu','selection','calibration']:
    print('computing',role,flush=True)
    with np.load(TEMP/f'{role}.npz') as f: batch=dict(f)
    x,y=batch['x'],batch['y'];valid=x[:,:,2].any((1,2,3))
    ts={k:torch.as_tensor(batch[k]) for k in ('x','sid','time','y')}
    manifest=read(BASE/('external_manifest.json' if role=='external_ntu' else 'manifest.json'))
    rows=manifest if role=='external_ntu' else [r for r in manifest if r['split']==role]
    assert [r['name'] for r in rows]==batch['names'].tolist()
    person=np.array([r['person'] for r in rows])
    q=np.array([r.get('reliable_fraction',0) for r in rows])
    probs={'joint_id':np.stack([checkpoint('joint_id',s,ts) for s in seeds])}
    if role=='evaluation':
        for k in CORE:
            ps=[];sortrows=[]
            for s in seeds:
                p=checkpoint(k,s,ts);ps.append(p)
                with np.load(BASE/'runs'/f'{k}_{s}/evaluation_predictions.npz') as saved:
                    check(f'{role}/{k}_{s}',p,saved['p'])
                scores,v=evaluate.scores(ts,p)
                results=[evaluate.selective(y,p,scores[metric],v,corelock['thresholds'][f'{k}_{s}'][metric]['threshold']) for metric in ('confidence','entropy','evidence')]
                sortrows.append([d['risk_curve'][169] for d in results]+[results[2]['coverage']])
            probs[k]=np.stack(ps)
            report['appendix'][k]=np.mean(sortrows,axis=0).tolist()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        feature=dict(zip(('geom','part','series'),map(np.stack,zip(*(fusion.describe(c) for c in x)))))
    for n in ((335,561) if role in ('evaluation','external_ntu') else (335,)):
        mp=tem/f'model{n}.npz'
        assert sha(mp)==read(tem/'FREEZE.json')['files'][mp.name]
        with np.load(mp) as model: geo=fusion.predict(feature,model)
        for k,g in geo.items():
            tag=f'{n}_{k}'
            probs[tag]=np.stack([fusion.prob(np.log(p.clip(1e-20))+4*g) for p in probs['joint_id']])
            probs[tag+'_only']=fusion.prob(4*g)[None,...]
        tag=f'{n}_old_part_time'
        probs[f'{n}_pool']=probs[tag].mean(0,keepdims=True)
        probs[f'{n}_weight']=mix(probs[tag],probs[tag+'_only'][0],16)
        if role=='evaluation' and n==335:
            probs['legacy_geometry']=np.stack([fusion.prob(np.log(p.clip(1e-20))+4*geo['old']) for p in probs['legacy_core']])
    if role in ('evaluation','external_ntu'):
        with np.load(tem/f'{role}_predictions.npz') as archived:
            for k,p in probs.items():
                if k in archived: check(f'{role}/{k}',p,archived[k])
        with np.load(body/f'{role}_predictions.npz') as old:
            for k in ('joint_id','legacy_geometry'):
                if k in probs: check(f'{role}/{k}',probs[k],np.stack([old[f'{k}_{s}'] for s in seeds]))
    role_metrics={k:performance(y,p,valid) for k,p in probs.items()}
    report['roles'][role]={'n':len(y),'valid':int(valid.sum()),'metrics':role_metrics}
    if role=='evaluation':
        assert set(prior['methods'])==set(role_metrics)
        for k,m in role_metrics.items():
            for f in FIELDS: np.testing.assert_allclose(m[f],prior['methods'][k][f],atol=1e-7)
        budget=role_metrics['335_old']['fpr']
        report['within_budget']=sorted((k for k,m in role_metrics.items() if m['fpr']<=budget+1e-12),key=lambda k:-role_metrics[k]['accuracy'])
        report['pool_minus_single_ci']=paired(y,valid,person,probs['561_old_part_time'],probs['561_pool'])
        report['macro_f1_difference_ci']={}
        for right,left in [('335_old','561_old_part_time'),('335_old','561_old'),('561_old','561_old_part_time'),('335_old','335_old_part_time')]:
            report['macro_f1_difference_ci'][left+' minus '+right]=fusion.paired_intervals(y,valid,person,probs[left],probs[right])
    if role in ('selection','calibration'):
        features,support=specialist.extract(batch); lock=read(cal/'freeze.json')
        assert sha(cal/'specialist335.npz')==lock['model']
        with np.load(cal/'specialist335.npz') as m: scores=specialist.evidence(features,m)
        p=probs['335_old_part_time'][0]
        before,after,allowed,_,_=specialist.apply(p,valid,support,scores,lock['threshold'])
        pos=allowed & (y==1);neg=allowed & (y>=2)
        ranks=[]
        for column in (p[:,1],scores):
            u=column[pos,None];v=column[None,neg]
            ranks.append(float(((u>v)+0.5*(u==v)).sum()))
        report['roles'][role]['push_check']={'candidates':int(allowed.sum()),'missed_push':int(((y==1)&(before>=2)).sum()),'eligible_push':int(pos.sum()),'eligible_normal':int(neg.sum()),'recovered':int(((y==1)&(before>=2)&(after==1)).sum()),'new_false_alert':int(((y>=2)&(before>=2)&(after==1)).sum()),'pairs':int(pos.sum()*neg.sum()),'rank_wins':ranks,'normals_above_all_push':int((scores[neg]>scores[pos].max()).sum()) if pos.any() else None}
    np.savez_compressed(TEMP/f'fresh_{role}.npz',y=y,valid=valid,person=person,q=q,names=batch['names'],**probs)
    save(OUT/'inference_checks.json',report)
    print(role,len(probs),'done',flush=True)

