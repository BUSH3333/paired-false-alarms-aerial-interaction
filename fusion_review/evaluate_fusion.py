
"""Grouped development selection and frozen scoring of fusion variants."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
SEEDS = (17, 42, 2026)
WEIGHTS = (1, 2, 3, 4, 5, 6, 8, 12, 16)
FIELDS = ('accuracy', 'macro_f1', 'precision', 'recall', 'focus_f1', 'auc', 'fpr')
BOOTSTRAP = 5000

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, obj):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2, allow_nan=False)

def softmax(scores):
    shifted = scores - scores.max(axis=-1, keepdims=True)
    exponents = np.exp(shifted)
    return exponents / exponents.sum(axis=-1, keepdims=True)

def mix(base, geometry, weight):
    if weight == 4:
        return base
    return softmax(np.log(base.clip(1e-30)) +
                   ((weight - 4) / 4) * np.log(geometry.clip(1e-30)))

def confusion(y, p, valid):
    pred = np.where(valid, p.argmax(axis=-1), 6)
    return np.bincount(y * 7 + pred, minlength=42).reshape(6, 7)

def metric_arrays(cm):
    hits = np.diagonal(cm[..., :6], axis1=-2, axis2=-1)
    true_count = cm.sum(axis=-1)
    predicted_count = cm[..., :6].sum(axis=-2)
    focus_hits = cm[..., :2, :2].sum(axis=(-2,-1))
    false_alarms = cm[..., 2:, :2].sum(axis=(-2,-1))
    focus_count = true_count[..., :2].sum(axis=-1)
    normal_count = true_count[..., 2:].sum(axis=-1)
    return {
        'accuracy': hits.sum(axis=-1) / np.maximum(true_count.sum(axis=-1), 1),
        'macro_f1': (2 * hits / np.maximum(true_count + predicted_count, 1)).mean(axis=-1),
        'precision': focus_hits / np.maximum(focus_hits + false_alarms, 1),
        'recall': focus_hits / np.maximum(focus_count, 1),
        'focus_f1': (2 * focus_hits) / np.maximum(focus_count + focus_hits + false_alarms, 1),
        'fpr': false_alarms / np.maximum(normal_count, 1),
        'correct': hits.sum(axis=-1),
        'focus_hits': focus_hits,
        'false_alarms': false_alarms,
    }

def performance(y, probs, valid):
    cm = np.stack([confusion(y, p, valid) for p in probs])
    res = {k: float(v.mean()) for k, v in metric_arrays(cm).items()}
    scores = probs[:, valid, :2].sum(axis=-1)
    truth = y[valid] < 2
    positive = scores[:, truth, None]
    negative = scores[:, None, ~truth]
    res['auc'] = float(((positive > negative) + .5 * (positive == negative)).mean())
    res['per_model_correct'] = metric_arrays(cm)['correct'].tolist()
    res['per_model_FPR_count'] = metric_arrays(cm)['false_alarms'].tolist()
    return res

def now():
    return datetime.now(timezone.utc).isoformat()

def train_side_paths(root):
    return {
        'fused': root/'phase_refinement_v1/grouped_run/predictions.npz',
        'geometry': root/'interaction_temporal_v1/run/oof_predictions.npz',
    }

def choose(root, out):
    files = train_side_paths(root)
    with np.load(files['fused']) as a, np.load(files['geometry']) as b:
        y, base, geom = a['y'], a['single'], b['old_part_time']
        np.testing.assert_array_equal(y, b['y'])
        np.testing.assert_array_equal(a['groups'], b['groups'])
        np.testing.assert_allclose(a['ensemble'], base.mean(axis=0), atol=1e-10)
        assert base.shape == (len(SEEDS),335,6) and geom.shape == (335,6)
        group_sizes = sorted(int((a['groups'] == g).sum()) for g in np.unique(a['groups']))
    valid = np.ones(y.shape, bool)
    scores = {w: performance(y, mix(base, geom, w), valid) for w in WEIGHTS}
    reference = scores[4]
    def passes(s):
        return (s['fpr'] <= reference['fpr'] + 1e-12 and
                s['recall'] >= reference['recall'] - 1e-12 and
                s['macro_f1'] >= reference['macro_f1'] - 1e-12)
    eligible = [w for w in WEIGHTS if passes(scores[w])]
    winner = max(eligible,key=lambda w: (scores[w]['accuracy'],scores[w]['macro_f1'],-abs(w-4)))
    save(out/'fusion_selection.json', {
        'frozen_utc': now(), 'run_sha256': digest(Path(__file__)),
        'input_sha256': {k: digest(v) for k,v in files.items()},
        'selection_data': '335 UAV-Human training-side grouped out-of-fold clips',
        'fold_sizes': group_sizes, 'seeds': SEEDS, 'grid': WEIGHTS,
        'selection_rule': 'maximize accuracy with recall and macro F1 >= baseline FPR <= baseline; ties: macro F1, then distance to 4',
        'selected_weight': winner, 'eligible': eligible, 'oof_metrics': scores,
        'additional_fixed_comparator': 'mean per-seed probabilities at weight 4 before argmax',
        'oof_probability_pool': performance(y,base.mean(axis=0,keepdims=True),valid),
        'scoring_plan': ('Compare the locked weight and fixed pooling with weight 4 of the '
                         'same model. Score the 335-clip fit on the historical 112-clip '
                         'training-side check and the 561-clip fit on retrospective UAV '
                         'and NTU. Record all comparisons without reselection.'),
        'bootstrap': {'seed': 20261124,'reps': BOOTSTRAP,'cluster': 'main participant',
                      'statistics': ['accuracy','macro_f1','recall','fpr']},
    })
    print('OOF baseline / chosen / fixed pool:', {k: round(reference[k]*100,2) for k in FIELDS},
          winner, {k: round(scores[winner][k]*100,2) for k in FIELDS},
          {k: round(performance(y,base.mean(axis=0,keepdims=True),valid)[k]*100,2) for k in FIELDS})

def paired(y, valid, people, reference, candidate):
    groups = [np.flatnonzero(people==key) for key in np.unique(people)]
    def cube(probs):
        return np.stack([np.stack([confusion(y[ix],p[ix],valid[ix]) for p in probs]) for ix in groups])
    weights = np.random.default_rng(20261124).multinomial(
        len(groups), np.full(len(groups),1/len(groups)), BOOTSTRAP)
    left = metric_arrays(np.tensordot(weights,cube(candidate),axes=1))
    right = metric_arrays(np.tensordot(weights,cube(reference),axes=1))
    return {key: np.quantile(left[key].mean(axis=1) - right[key].mean(axis=1),[.025,.975]).tolist()
            for key in ('accuracy','macro_f1','recall','fpr')}

def load_frozen_eval(root, role):
    path = root/'interaction_temporal_v1/run'/f'{role}_predictions.npz'
    with np.load(path) as d:
        return (d['y'], d['valid'], d['person'], d['561_old_part_time'],
                d['561_old_part_time_only'], path)

def load_calibration(root):
    sys.path[:0] = [str(root/'interaction_temporal_v1'), str(root/'action_geometry_v1')]
    from run import load_features, predict, compare, prob
    path = root/'interaction_temporal_v1/run/model335.npz'
    data, y, valid, rows = load_features('calibration')
    with np.load(path) as model:
        geometric_scores = predict(data,dict(model))
    _, pred = compare('calibration',geometric_scores,y,valid)
    return y,valid,np.array([r['person'] for r in rows]),pred['old_part_time'],prob(
        4*geometric_scores['old_part_time']),path

def evaluate(root, out):
    lock = out/'fusion_selection.json'
    frozen = json.loads(lock.read_text(encoding='utf-8'))
    assert frozen['run_sha256']==digest(Path(__file__))
    assert frozen['input_sha256']=={k:digest(v) for k,v in train_side_paths(root).items()}
    weight = frozen['selected_weight']
    results = {'selection_sha256': digest(lock),'selected_weight':weight,
               'evaluated_utc':now(),'roles':{}}
    for role in ('calibration','evaluation','external_ntu'):
        values = load_calibration(root) if role=='calibration' else load_frozen_eval(root,role)
        y,valid,people,base,geom,path = values
        if geom.ndim==3:
            assert geom.shape[0]==1
            geom=geom[0]
        assert base.shape==(3,len(y),6) and geom.shape==(len(y),6)
        assert np.isfinite(base).all() and np.isfinite(geom).all()
        methods = {'baseline':base, 'selected_weight':mix(base,geom,weight),
                   'probability_pool':base.mean(axis=0,keepdims=True)}
        metrics={k:performance(y,v,valid) for k,v in methods.items()}
        results['roles'][role]={
            'n':len(y),'n_valid':int(valid.sum()),'n_people':len(np.unique(people)),
            'archive':str(path.relative_to(root)), 'archive_sha256':digest(path),
            'metrics':metrics,
            'diff_ci':{k:paired(y,valid,people,base,v) for k,v in methods.items() if k!='baseline'},
        }
        print(role,len(y),{k:{m:round(v[m]*100,2) for m in FIELDS} for k,v in metrics.items()},flush=True)
    save(out/'fusion_results.json',results)

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('choose','evaluate'))
    parser.add_argument('--original-outputs',required=True,type=Path)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    (choose if args.phase=='choose' else evaluate)(args.original_outputs.resolve(),args.out.resolve())

