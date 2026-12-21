import argparse
import hashlib
import json
import os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '2'
sys.dont_write_bytecode = True
import numpy as np
from features import describe, temporal_stats
from geometry import distance, transform

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'core_validation_v1'
OLD = HERE.parent / 'action_geometry_v1'
sys.path.insert(0, str(BASE))
from evaluate import with_unknown, binary

SEEDS = [17, 42, 2026]
ARMS = {'old': ['geom'], 'part': ['part'], 'old_part': ['geom', 'part'],
        'old_part_time': ['geom', 'part', 'time']}
ROLES = ['fit', 'selection', 'calibration', 'evaluation', 'external_ntu']
METRICS = ['acc', 'macro_f1', 'precision', 'recall', 'f1', 'auc', 'normal_fpr']


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def protocol():
    files = [HERE / 'features.py', HERE / 'run.py', OLD / 'geometry.py', OLD / 'experiment.py',
             OLD / 'SELECTION_FREEZE.json', OLD / 'geometry.npz', BASE / 'evaluate.py',
             BASE / 'manifest.json', BASE / 'external_manifest.json']
    files += [BASE / (r + '.npz') for r in ROLES]
    files += [OLD / (r + '_predictions.npz') for r in ROLES[1:]]
    return dict(arms=ARMS, seeds=SEEDS, training_raw_audit={'fit_clips':335,'native_frames':38886,'body_counts':{'2':38886}},
        primary='OOF-selected geometry fused with existing joint-ID lite, 561 official train vs historical incumbent 335. Separate size-matched old and new and standalone geometric controls.',
        choice='Highest pooled out-of-fold 6-class macro-F1 of geometric classifier on 335 only; leave each existing subject/day component out once (6 unequal components). Tie: listed order. Fixed 114 evaluation before refit. No gradient updates to pre-existing 3 neural networks.',
        fitting='First fit geometry on 335 only; after method selection freeze, refit each exact same geometry arm on 561=335+114+112. No post-refit validation or threshold fitting on those 561.',
        model='Per-view train median/IQR, clipped standardized coordinates, median pair-distance RBF. Equal kernel average, single ridge penalty .05. Fixed fusion softmax(log p_joint_ID + 4*ridge). Unknown when structurally empty.',
        temporal='32 common positions. Three zero-sum contrasts x 3 temporal dilations, fit-only quartile exceedance and clip response tails. This is a custom model, not MiniRocket or IGFormer.',
        metrics='acc,macro-F1,pooled kick/push P R F1, rank AUC over valid, normal FPR; 6-class argmax, unknown retained in recall. Average seed-specific metrics. 2000 paired main-person bootstrap replicates, not independent seed replicates.',
        limits='Historical official test and NTU results known from prior work. Official aerial score retrospective, NTU fixed-camera cross-domain, opponent IDs incomplete. No independent new aerial data.',
        files={str(p.relative_to(HERE.parent)):sha(p) for p in files})


def load_features(role):
    raw = np.load(BASE / (role + '.npz'))
    rows = read(BASE / ('external_manifest.json' if role == 'external_ntu' else 'manifest.json'))
    if role != 'external_ntu':
        rows = [r for r in rows if r['split'] == role]
    assert [r['name'] for r in rows] == raw['names'].tolist()
    y = raw['y']
    assert [r['target'] for r in rows] == y.tolist()
    x = raw['x']
    parts = list(zip(*(describe(clip) for clip in x)))
    return dict(zip(['geom','part','series'], map(np.stack, parts))), y, x[:,:,2].any((1,2,3)), rows


def subset(data, mask):
    return {k:v[mask] for k,v in data.items()}


def normalize_fit(values):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nan_to_num(np.nanmedian(values, axis=0))
        q = np.nanquantile(values, [.25,.75], axis=0)
    scale = np.maximum(np.nan_to_num(q[1]-q[0]), .1)
    train = transform(values, med, scale).astype(np.float64)
    dist = distance(train, train)
    bw = max(float(np.median(dist[np.triu_indices(len(train), 1)])), 1e-6)
    return dict(med=med, scale=scale, train=train, bw=bw), np.exp(-dist/bw)


def fit(data, y):
    time_features, thresholds = temporal_stats(data['series'])
    model = dict(thresholds=thresholds)
    kernels = {}
    for name, values in [('geom', data['geom']), ('part', data['part']), ('time', time_features)]:
        state, kernels[name] = normalize_fit(values)
        model.update({name+'_'+k:v for k,v in state.items()})
    for arm, views in ARMS.items():
        kernel = np.mean([kernels[k] for k in views], axis=0)
        model['dual_'+arm] = np.linalg.solve(kernel + .05*np.eye(len(y)), np.eye(6)[y])
    return model


def predict(data, model):
    time_features, _ = temporal_stats(data['series'], model['thresholds'])
    kernels = {}
    for k, v in [('geom',data['geom']), ('part',data['part']), ('time',time_features)]:
        encoded = transform(v, model[k+'_med'], model[k+'_scale']).astype(np.float64)
        kernels[k] = np.exp(-distance(encoded,model[k+'_train']) / model[k+'_bw'])
    return {arm:np.mean([kernels[k] for k in views], axis=0) @ model['dual_'+arm] for arm,views in ARMS.items()}


def prob(scores):
    e = np.exp(scores-scores.max(1,keepdims=True))
    return e/e.sum(1,keepdims=True)


def metric(y, p, valid):
    m = with_unknown(y,p,valid)
    b = binary(y,p,valid)
    return dict(acc=m['acc'], macro_f1=m['macro_f1'], precision=b['precision'], recall=b['recall'],
                f1=b['f1'], auc=b['auc_accepted'], normal_fpr=b['normal_fpr'], class_recall=m['recall'],
                unknown=m['unknown'], confusion=m['confusion'])


def aggregate(y, probs, valid):
    rows = [metric(y,p,valid) for p in probs]
    return dict(mean={k:float(np.mean([row[k] for row in rows])) for k in METRICS},
                unknown=rows[0]['unknown'], seed_metrics=rows)


def compare(role, geom, y, valid):
    out, preds = {}, {}
    with np.load(OLD / (role+'_predictions.npz')) as old:
        np.testing.assert_array_equal(old['y'],y)
        np.testing.assert_array_equal(old['valid'],valid)
        for arm, scores in geom.items():
            p = np.stack([prob(np.log(old['joint_id_'+str(s)].clip(1e-20))+4*scores) for s in SEEDS])
            out[arm] = aggregate(y,p,valid)
            out[arm+'_only'] = aggregate(y,[prob(4*scores)],valid)
            preds[arm] = p
        preds['incumbent'] = np.stack([old['joint_id_geometry_'+str(s)] for s in SEEDS])
        out['incumbent'] = aggregate(y,preds['incumbent'],valid)
    return out,preds


def train_phase(out):
    out.mkdir(parents=True, exist_ok=True)
    assert not (out/'PROTOCOL.json').exists(), 'Use a new output directory'
    write(out/'PROTOCOL.json',dict(created_utc=timestamp(),spec=protocol()))
    data,y,valid,rows = load_features('fit')
    groups = np.array([r['group'] for r in rows])
    oof = {k:np.zeros((len(y),6)) for k in ARMS}
    folds = {}
    for group in sorted(set(groups)):
        val = groups == group
        assert len(np.unique(y[~val])) == 6
        assert not {r['person'] for r,v in zip(rows,val) if v} & {r['person'] for r,v in zip(rows,val) if not v}
        assert not {r['day'] for r,v in zip(rows,val) if v} & {r['day'] for r,v in zip(rows,val) if not v}
        scores = predict(subset(data,val),fit(subset(data,~val),y[~val]))
        folds[group] = dict(n=int(val.sum()), classes=np.bincount(y[val],minlength=6).tolist(), scores={})
        for k in scores:
            oof[k][val] = prob(4*scores[k])
            folds[group]['scores'][k] = metric(y[val],oof[k][val],valid[val])['macro_f1']
        print('group',group, int(val.sum()),flush=True)
    metrics = {k:metric(y,v,valid) for k,v in oof.items()}
    chosen = max(ARMS,key=lambda k:metrics[k]['macro_f1'])
    np.savez_compressed(out/'oof_predictions.npz',y=y,groups=groups,**oof)
    write(out/'CHOICE.json',dict(chosen=chosen,created_utc=timestamp(),pooled=metrics,folds=folds))
    print('Frozen method',chosen,flush=True)
    model = fit(data,y)
    np.savez_compressed(out/'model335.npz',**model)
    new,y_selection,ok,_ = load_features('selection')
    scores = predict(new,model)
    result,pred = compare('selection',scores,y_selection,ok)
    np.testing.assert_allclose(pred['old'],pred['incumbent'],atol=1e-6)
    write(out/'SELECTION.json',result)
    spare,y_spare,_,_ = load_features('calibration')
    more = {k:np.concatenate([data[k],new[k],spare[k]]) for k in data}
    labels = np.concatenate([y,y_selection,y_spare])
    assert len(labels)==561
    np.savez_compressed(out/'model561.npz',**fit(more,labels))
    write(out/'FREEZE.json',dict(created_utc=timestamp(),chosen=chosen,
        files={k:sha(out/k) for k in ['PROTOCOL.json','CHOICE.json','SELECTION.json','model335.npz','model561.npz']}))
    print('Frozen both sample budgets',flush=True)


def paired_intervals(y,valid,persons,left,right):
    groups=[np.flatnonzero(persons==g) for g in np.unique(persons)]
    def matrices(pred):
        coded=np.where(valid,pred.argmax(-1),6)
        return np.stack([[np.bincount(y[ix]*7+p[ix],minlength=42).reshape(6,7) for p in coded] for ix in groups])
    def scores(cm):
        pos=np.diagonal(cm[...,:6],axis1=-2,axis2=-1)
        acc=pos.sum(-1)/cm.sum((-1,-2))
        f1=(2*pos/np.maximum(cm.sum(-1)+cm[...,:6].sum(-2),1)).mean(-1)
        return np.stack([acc.mean(1),f1.mean(1)],axis=1)
    rng=np.random.default_rng(20261118)
    weights=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),2000)
    diff=scores(np.tensordot(weights,matrices(left),1))-scores(np.tensordot(weights,matrices(right),1))
    return dict(zip(['acc','macro_f1'],np.quantile(diff,[.025,.975],axis=0).T.tolist()))


def evaluate_phase(out):
    assert not (out/'RESULTS.json').exists(), 'Completed evaluation already exists'
    assert read(out/'PROTOCOL.json')['spec']==protocol()
    lock = read(out/'FREEZE.json')
    assert all(sha(out/k)==v for k,v in lock['files'].items())
    chosen=lock['chosen']
    result={}
    for role in ['evaluation','external_ntu']:
        data,y,valid,rows=load_features(role)
        people=np.array([r['person'] for r in rows])
        result[role]={}
        arrays=dict(y=y,valid=valid,person=people,names=np.array([r['name'] for r in rows]))
        for size in [335,561]:
            with np.load(out/f'model{size}.npz') as model:
                geom=predict(data,dict(model))
            stats,pred=compare(role,geom,y,valid)
            if size==335:
                np.testing.assert_allclose(pred['old'],pred['incumbent'],atol=1e-6)
            result[role][str(size)]=stats
            for k,p in pred.items():
                arrays[f'{size}_{k}']=p
            for k,p in geom.items():
                arrays[f'{size}_{k}_only']=prob(4*p)
        pairs={'total':(f'561_{chosen}','335_incumbent'),'method_335':(f'335_{chosen}','335_old'),
               'method_561':(f'561_{chosen}','561_old'),'size_old':('561_old','335_old'),
               'size_chosen':(f'561_{chosen}',f'335_{chosen}')}
        result[role]['paired_ci']={k:paired_intervals(y,valid,people,arrays[a],arrays[b]) for k,(a,b) in pairs.items()}
        np.savez_compressed(out/(role+'_predictions.npz'),**arrays)
        print(role,len(y),'scored',flush=True)
    write(out/'RESULTS.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['fit','evaluate'])
    parser.add_argument('--out',type=Path,default=HERE/'run')
    args=parser.parse_args()
    (train_phase if args.phase=='fit' else evaluate_phase)(args.out)
