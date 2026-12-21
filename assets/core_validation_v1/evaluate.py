import datetime
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from models import ARMS,create,relations
from train import OUT,SEEDS,load,metrics,predict
from legacy_control import Legacy

base_create=create
ARMS=['legacy_core']+ARMS


def create(arm):
    return Legacy() if arm=='legacy_core' else base_create(arm)


def auc(y,score):
    pos=score[y];neg=score[~y]
    if not len(pos) or not len(neg):return None
    return float(((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg)))


def binary(y,p,accept=None):
    accept=np.ones(len(y),bool) if accept is None else accept
    truth=y<2;pred=(p.argmax(1)<2)&accept
    tp=int((pred&truth).sum());fp=int((pred&~truth).sum());fn=int((~pred&truth).sum())
    precision=tp/max(tp+fp,1);recall=tp/max(tp+fn,1)
    return dict(precision=precision,recall=recall,f1=2*precision*recall/max(precision+recall,1e-12),
        normal_fpr=fp/max((~truth).sum(),1),normal_fpr_accepted=fp/max((~truth&accept).sum(),1),
        auc_accepted=auc(truth[accept],p[accept,:2].sum(1)),tp=tp,fp=fp,fn_including_reject=fn,normal_rejected=int((~truth&~accept).sum()))


def with_unknown(y,p,valid):
    pred=np.where(valid,p.argmax(1),6);cm=np.zeros((6,7),int);np.add.at(cm,(y,pred),1)
    tp=np.diag(cm[:,:6]);precision=tp/np.maximum(cm[:,:6].sum(0),1);recall=tp/np.maximum(cm.sum(1),1)
    f1=2*precision*recall/np.maximum(precision+recall,1e-12)
    return dict(acc=float((pred==y).mean()),macro_f1=float(f1.mean()),confusion=cm.tolist(),precision=precision.tolist(),recall=recall.tolist(),f1=f1.tolist(),unknown=int((~valid).sum()))


def scores(data,p):
    with torch.no_grad():
        features,valid=relations(data['x'],data['sid'],data['time'],True,True)
        spatial=valid.float().mean((1,2,3)).numpy()
        temporal=features[:,:,3].mean((1,2,3)).numpy()
    evidence=np.sqrt(spatial*temporal)
    valid_input=(data['x'][:,:,2].sum((1,2,3))>0).numpy()
    out=dict(confidence=p.max(1),entropy=1+(p*np.log(p.clip(1e-12))).sum(1)/np.log(6),evidence=p.max(1)*np.sqrt(evidence))
    for score in out.values():score[~valid_input]=-1
    return out,valid_input


def selective(y,p,score,valid,threshold):
    accept=(score>=threshold)&valid
    ids=np.flatnonzero(accept)
    m=metrics(y[ids],p[ids]) if len(ids) else None
    order=np.argsort(-score,kind='stable');correct=(p.argmax(1)==y)&valid
    ranked=correct[order].astype(float)
    boundaries=np.r_[0,np.flatnonzero(np.diff(score[order]))+1,len(y)]
    for a,b in zip(boundaries[:-1],boundaries[1:]):ranked[a:b]=ranked[a:b].mean()
    risk=1-np.cumsum(ranked)/np.arange(1,len(y)+1)
    return dict(threshold=float(threshold),accepted=int(accept.sum()),coverage=float(accept.mean()),
        accepted_metrics=m,binary=binary(y,p,accept),selective_risk=None if m is None else 1-m['acc'],
        aurc=float(risk.mean()),risk_curve=risk.tolist(),overall_correct_accepted=float((correct&accept).mean()))


def corrupt(data,kind):
    d={k:v.clone() for k,v in data.items()}
    if kind in ['wrist_missing','ankle_missing']:
        for j in ([2,5] if kind=='wrist_missing' else [8,11]):d['x'][:,:,:,8:24,j]=0
    elif kind=='jitter':
        rng=torch.Generator().manual_seed(7711)
        d['x'][:,:,:2]+=torch.randn(d['x'][:,:,:2].shape,generator=rng)*.05*d['x'][:,:,2:3]
    elif kind=='local_swap':
        d['x'][:,:,:,8:24]=d['x'][:,:,:,8:24].flip(1)
        pieces=torch.tensor([0]*8+[1]*16+[2]*8)[None]
        d['sid']=torch.where(d['sid']>=0,d['sid']*3+pieces,d['sid'])
    elif kind in ['repeat_middle','static_monotonic']:
        d['x']=d['x'][:,:,:,16:17].expand(-1,-1,-1,32,-1).clone()
        d['sid']=d['sid'][:,16:17].expand(-1,32).clone()
        if kind=='repeat_middle':d['time']=d['time'][:,16:17].expand(-1,32).clone()
    return d


def calibrate_and_freeze():
    protocol=json.loads((OUT/'PROTOCOL.json').read_text(encoding='utf-8'))
    for name,expected in protocol['source_sha256'].items():
        assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==expected,name
    legacy=json.loads((OUT/'LEGACY_ADDENDUM.json').read_text())
    assert hashlib.sha256(Path(legacy['source']).read_bytes()).hexdigest()==legacy['source_sha256']
    assert hashlib.sha256((OUT/'legacy_control.py').read_bytes()).hexdigest()==legacy['adapter_sha256']
    data=load('calibration');thresholds={};weights={}
    for arm in ARMS:
        for seed in SEEDS:
            key=f'{arm}_{seed}';directory=OUT/'runs'/key
            assert (directory/'DONE.json').exists()
            ck=torch.load(directory/'best.pt',weights_only=True)
            assert ck['arm']==arm and ck['seed']==seed
            assert ck['protocol_sha256']==hashlib.sha256((OUT/'PROTOCOL.json').read_bytes()).hexdigest()
            with np.load(directory/'calibration_predictions.npz') as f:p=f['p']
            ss,valid=scores(data,p);thresholds[key]={}
            for name,s in ss.items():
                order=np.sort(s[valid])[::-1];k=min(len(order),math.ceil(.8*len(s)))
                threshold=float(order[k-1]) if k else float('inf')
                thresholds[key][name]=dict(threshold=threshold,calibration_coverage=float(((s>=threshold)&valid).mean()))
            weights[key]=hashlib.sha256((directory/'best.pt').read_bytes()).hexdigest()
    frozen=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),thresholds=thresholds,weights_sha256=weights,
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        external_protocol_sha256=hashlib.sha256((OUT/'EXTERNAL_AUDIT.json').read_bytes()).hexdigest(),
        external_data_sha256=hashlib.sha256((OUT/'external_ntu.npz').read_bytes()).hexdigest(),
        legacy_addendum_sha256=hashlib.sha256((OUT/'LEGACY_ADDENDUM.json').read_bytes()).hexdigest(),
        hard_reject_definition='zero observed joint entries; zero temporal edge support alone receives score zero and may be accepted if the calibration threshold is also zero',
        extra_predeclared_analysis=['test subset whose capture day occurs in none of the official-training pools; descriptive only and historical exposure remains','static middle-pose repetition with increasing original time, to distinguish removed motion from zero-time duplicate samples; no relabeling as normal','ranking curves average uniformly over tied scores to avoid file-order effects; actual calibrated thresholds include all ties'],
        primary_contrasts=[['evidence_time','pair_aug'],['evidence_mask','pair_aug'],['evidence_time','ctrgcn'],['evidence_time','legacy_core']])
    (OUT/'EVALUATION_FREEZE.json').write_text(json.dumps(frozen,indent=2))
    return frozen


def bootstrap(y,all_p,people,contrasts,cluster_label='main participant; co-actors unknown'):
    rng=np.random.default_rng(20261117);groups=[np.flatnonzero(people==p) for p in sorted(set(people))]
    deltas={a+' minus '+b:[] for a,b in contrasts}
    for _ in range(2000):
        ids=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
        for a,b in contrasts:
            delta=np.mean([metrics(y[ids],all_p[f'{a}_{seed}'][ids])['macro_f1']-metrics(y[ids],all_p[f'{b}_{seed}'][ids])['macro_f1'] for seed in SEEDS])
            deltas[a+' minus '+b].append(float(delta))
    return {k:dict(low=float(np.quantile(v,.025)),high=float(np.quantile(v,.975)),unit='macro-F1 proportion difference',replicates=2000,cluster=cluster_label,clusters=len(groups)) for k,v in deltas.items()}


def main():
    torch.set_num_threads(4)
    assert not (OUT/'RESULTS.json').exists(),'Final results already exist; do not overwrite after inspection.'
    frozen=calibrate_and_freeze()
    data=load('evaluation');y=data['y'].numpy();manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
    rows=[r for r in manifest if r['split']=='evaluation']
    train_days={r['day'] for r in manifest if r['official']=='train'}
    dayids=np.array([i for i,r in enumerate(rows) if r['day'] not in train_days],int)
    strata=dict(new_capture_day=dayids,low_reliability=np.array([i for i,r in enumerate(rows) if r['reliable_fraction']<.5],int),high_reliability=np.array([i for i,r in enumerate(rows) if r['reliable_fraction']>=.5],int))
    results={};all_p={};external=load('external_ntu');external_y=external['y'].numpy()
    for arm in ARMS:
        for seed in SEEDS:
            key=f'{arm}_{seed}';directory=OUT/'runs'/key
            model=create(arm);model.load_state_dict(torch.load(directory/'best.pt',weights_only=True)['state_dict'])
            p=predict(model,data);all_p[key]=p
            ss,valid=scores(data,p)
            out=dict(full=metrics(y,p),binary=binary(y,p),selective={name:selective(y,p,s,valid,frozen['thresholds'][key][name]['threshold']) for name,s in ss.items()},strata={},stress={})
            for name,ids in strata.items():
                out['strata'][name]=dict(n=len(ids),metrics=metrics(y[ids],p[ids]) if len(ids) else None,binary=binary(y[ids],p[ids]) if len(ids) else None)
            np.savez_compressed(directory/'evaluation_predictions.npz',y=y,p=p)
            external_p=predict(model,external);es,ev=scores(external,external_p)
            out['external_ntu']=dict(full=with_unknown(external_y,external_p,ev),binary=binary(external_y,external_p,ev),selective={name:selective(external_y,external_p,sc,ev,frozen['thresholds'][key][name]['threshold']) for name,sc in es.items()})
            np.savez_compressed(directory/'external_ntu_predictions.npz',y=external_y,p=external_p,valid=ev)
            for kind in ['wrist_missing','ankle_missing','jitter','local_swap','repeat_middle','static_monotonic']:
                d=corrupt(data,kind);sp=predict(model,d)
                np.savez_compressed(directory/(kind+'_predictions.npz'),y=y,p=sp)
                if kind in ['repeat_middle','static_monotonic']:
                    sc,sv=scores(d,sp)
                    coverage={name:float(((value>=frozen['thresholds'][key][name]['threshold'])&sv).mean()) for name,value in sc.items()}
                    out['stress'][kind]=dict(mean_max_confidence=float(sp.max(1).mean()),prediction_agreement=float((sp.argmax(1)==p.argmax(1)).mean()),mean_positive_probability=float(sp[:,:2].sum(1).mean()),calibrated_coverage=coverage,scope='motion-removal diagnostic, not scored as negative class; duplicate timestamps have zero temporal support by construction, monotonically increasing timestamps do not')
                else:
                    out['stress'][kind]=dict(metrics=metrics(y,sp),binary=binary(y,sp),valid_fraction=float(d['x'][:,:,2].mean()))
            single={k:v[:1] for k,v in data.items()};model.eval()
            with torch.no_grad():
                for _ in range(10):model(single['x'],single['sid'],single['time'])
                start=time.perf_counter()
                for _ in range(100):model(single['x'],single['sid'],single['time'])
            out['cpu_cached_forward_ms']=(time.perf_counter()-start)*10
            results[key]=out
            print(json.dumps(dict(done=key,acc=out['full']['acc'],macro_f1=out['full']['macro_f1'])),flush=True)
    people=np.array([r['person'] for r in rows])
    summary=dict(protocol='frozen six-class retrospective official-person test; historical exposure unresolved',n=len(y),results=results,
        strata_counts={k:len(v) for k,v in strata.items()},paired_cluster_ci=bootstrap(y,all_p,people,frozen['primary_contrasts']),
        new_day_cluster_ci=bootstrap(y[dayids],{k:v[dayids] for k,v in all_p.items()},np.array([rows[i]['day'] for i in dayids]),frozen['primary_contrasts'],'capture day; few clusters, exploratory interval only'))
    (OUT/'RESULTS.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':main()
