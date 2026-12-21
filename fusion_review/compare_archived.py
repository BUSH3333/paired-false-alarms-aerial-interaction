
"""Compare archived six-class decision rules on the common 212-clip cohort."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_fusion import SEEDS, digest, mix, paired, performance, save

CORE = {
    'legacy_core': '原始 ST-GCN-lite', 'lite_plain': '结构化轻量骨干',
    'lite_aug': '结构化骨干＋增强', 'pair_aug': '普通双人关系',
    'evidence_mask': '观测与断点约束', 'evidence_time': '约束＋原帧间隔',
    'ctrgcn': 'CTR-GCN',
}
OLD = {
    'joint_id': '关节身份 ST-GCN-lite',
    'legacy_geometry': '原骨干＋原几何',
}
VIEWS = {
    'old': '原几何', 'part': '部位几何',
    'old_part': '原几何＋部位几何',
    'old_part_time': '几何时序',
}

def main(root, lock_dir, out):
    core = root/'core_validation_v1'
    geom = root/'action_geometry_v1'
    temporal = root/'interaction_temporal_v1/run/evaluation_predictions.npz'
    freeze_file = lock_dir/'fusion_selection.json'
    frozen = json.loads(freeze_file.read_text(encoding='utf8'))
    checked_file = lock_dir/'fusion_results.json'
    previous = json.loads(checked_file.read_text(encoding='utf8'))
    assert previous['selection_sha256'] == digest(freeze_file)
    assert previous['roles']['evaluation']['archive_sha256'] == digest(temporal)
    weight = frozen['selected_weight']
    inputs = {}
    variants = {}
    scores = {}

    def remember(path):
        inputs[str(path.relative_to(root))] = digest(path)

    with np.load(temporal) as series, np.load(core/'evaluation.npz') as cohort:
        y, valid, person = series['y'], series['valid'], series['person']
        rows = [r for r in json.loads((core/'manifest.json').read_text(encoding='utf8'))
                if r['split']=='evaluation']
        np.testing.assert_array_equal(series['names'], cohort['names'])
        np.testing.assert_array_equal(y, cohort['y'])
        np.testing.assert_array_equal(series['names'], [r['name'] for r in rows])
        np.testing.assert_array_equal(y, [r['target'] for r in rows])
        np.testing.assert_array_equal(person, [r['person'] for r in rows])
        np.testing.assert_array_equal(valid, cohort['x'][:,:,2].any((1,2,3)))
        assert len(y)==212 and valid.all() and len(np.unique(person))==26
        assert np.bincount(y,minlength=6).tolist()==[36,36,35,35,35,35]
        assert len(np.unique(series['names']))==len(y)
        remember(temporal)
        remember(core/'manifest.json')
        remember(core/'evaluation.npz')

        def add(key, title, group, fit_count, p):
            if p.ndim==2: p=p[None,...]
            assert p.shape[1:]==(212,6)
            assert np.isfinite(p).all() and (p>=0).all()
            np.testing.assert_allclose(p.sum(axis=-1),1,atol=1e-6)
            variants[key]=p
            scores[key]=dict(title=title,group=group,fit_count=fit_count,**performance(y,p,valid))

        for key, title in CORE.items():
            probs=[]
            for seed in SEEDS:
                path=core/'runs'/f'{key}_{seed}'/'evaluation_predictions.npz'
                with np.load(path) as item:
                    np.testing.assert_array_equal(y,item['y'])
                    probs.append(item['p'])
                remember(path)
            add(key,title,'神经基线',335,np.stack(probs))

        old_path=geom/'evaluation_predictions.npz'
        with np.load(old_path) as item:
            np.testing.assert_array_equal(y,item['y'])
            np.testing.assert_array_equal(valid,item['valid'])
            for key,title in OLD.items():
                p=np.stack([item[f'{key}_{seed}'] for seed in SEEDS])
                add(key,title,'旧版对照',335,p)
            from_old=np.stack([item[f'joint_id_geometry_{seed}'] for seed in SEEDS])
            np.testing.assert_allclose(from_old,series['335_old'],atol=1e-6)
            # Separate historic implementation only when its probabilities differ.
            if not np.allclose(item['geometry_only'],series['335_old_only'],atol=1e-6):
                add('legacy_geometry_only','早期原几何单支','旧版对照',335,item['geometry_only'])
        remember(old_path)

        for size in (335,561):
            for key,title in VIEWS.items():
                prefix=f'{size}_{key}'
                add(prefix,f'{title}融合','融合',size,series[prefix])
                add(prefix+'_only',f'{title}单支','几何单支',size,series[prefix+'_only'])
            base=series[f'{size}_old_part_time']
            geometry=series[f'{size}_old_part_time_only']
            add(f'{size}_weight',f'高几何权重（{weight}）','融合',size,mix(base,geometry,weight))
            add(f'{size}_pool','三种子概率集成','概率集成',size,base.mean(axis=0))

    for k, old_key in [('561_old_part_time','baseline'),('561_weight','selected_weight'),
                       ('561_pool','probability_pool')]:
        for metric,val in previous['roles']['evaluation']['metrics'][old_key].items():
            np.testing.assert_allclose(scores[k][metric],val,atol=1e-12)

    budget=scores['335_old']['fpr']
    admissible=[key for key,m in scores.items() if m['fpr']<=budget+1e-12]
    def rank(key):
        m=scores[key]
        return m['accuracy'], m['macro_f1'], m['recall'], -m['fpr']
    candidate=max(admissible,key=rank)
    ranking=sorted(admissible,key=rank,reverse=True)
    # Test whether a scheme is dominated when higher accuracy and recall and lower FPR all matter.
    def is_dominated(key):
        a=scores[key]
        return any(
            round(b['accuracy'],12)>=round(a['accuracy'],12) and
            round(b['recall'],12)>=round(a['recall'],12) and
            round(b['fpr'],12)<=round(a['fpr'],12) and
            (b['accuracy']>a['accuracy']+1e-12 or b['recall']>a['recall']+1e-12 or
             b['fpr']<a['fpr']-1e-12)
            for b in scores.values()
        )
    comparators = dict.fromkeys((ranking[1], '561_old_part_time', '335_old', 'ctrgcn'))
    comparisons = {
        key:paired(y,valid,person,variants[key],variants[candidate])
        for key in comparators if key!=candidate
    }
    report=dict(
        cohort={'n':len(y),'n_people':len(np.unique(person)),'class_counts':[36,36,35,35,35,35],
                'scope':'Retrospective, full coverage of provided clipped UAV-Human skeleton inputs'},
        criterion={'fpr_ceiling':budget,'ceiling_source':'original 335-clip fusion empirical FPR',
                   'sort':'accuracy, then macro F1, then focus recall, then lower FPR',
                   'note':'post hoc comparison of frozen decisions, no thresholds tuned on evaluation'},
        selected=candidate, budget_ranking=ranking,
        max_accuracy=max(scores,key=rank),
        max_recall=max(scores,key=lambda k:scores[k]['recall']),
        per_fit_budget={
            str(n):max([k for k in admissible if scores[k]['fit_count']==n],key=rank)
            for n in (335,561)
        },
        nondominated=[key for key in scores if not is_dominated(key)],
        selected_minus_comparator_ci=comparisons, methods=scores, archive_sha256=inputs,
        weight_protocol_sha256=digest(freeze_file), round2_result_sha256=digest(checked_file),
    )
    save(out,report)
    print('Methods:',len(scores),'within budget:',len(admissible), 'winner:',candidate)
    for key in sorted(scores,key=rank,reverse=True):
        s=scores[key]
        nums=' '.join(f'{s[n]*100:6.2f}' for n in ('accuracy','macro_f1','recall','fpr'))
        print(f'{key:24s} {s["fit_count"]} {nums} {s["title"]}')
    print('Selected paired differences', json.dumps(comparisons))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--original-outputs',required=True,type=Path)
    ap.add_argument('--previous',type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument('--out',type=Path,default=Path(__file__).with_name('algorithm_comparison.json'))
    args=ap.parse_args()
    main(args.original_outputs.resolve(),args.previous.resolve(),args.out.resolve())

