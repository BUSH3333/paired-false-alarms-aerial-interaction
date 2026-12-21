import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
sys.dont_write_bytecode = True
import numpy as np
import torch
from geometry import fit_geometry, geometry_scores, descriptors

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / 'core_validation_v1'
sys.path.insert(0, str(BASE))
import train
from replay import Legacy
from evaluate import binary, with_unknown

SEEDS = [17, 42, 2026]
ARMS = ['legacy_core', 'joint_id', 'legacy_geometry', 'joint_id_geometry']
ROLES = ['fit', 'selection', 'calibration', 'evaluation', 'external_ntu']
read = lambda path: json.loads(path.read_text(encoding='utf-8'))
def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def data(role):
    with np.load(BASE / f'{role}.npz') as f:
        return {k:torch.from_numpy(f[k]) for k in ['x','sid','time','y']}

class JointID(Legacy):
    def __init__(self):
        super().__init__()
        self.joint_id = torch.nn.Parameter(torch.zeros(1, 32, 1, 12))

    def forward(self, x, sid, time):
        flat = x.reshape(-1, 3, 32, 12)
        z = self.base.input_block(flat) + self.joint_id * flat[:, 2:3]
        for block in self.base.blocks:
            z = block(z)
        logits = self.base.fc(z.mean((2, 3), keepdim=True))
        return logits.reshape(len(x), 2, 6).mean(1)

def freeze():
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        scope='exploratory follow-up after published historical test diagnostics; no independently sealed aerial validation',
        baseline='three frozen legacy_core checkpoints from core_validation_v1',
        arms=ARMS, diagnostic_only='geometry-only kernel classifier',
        selection='highest three-seed mean six-class macro-F1 on selection among four arms; earliest listed arm breaks ties; equal class costs; report positive recall and normal FPR as trade-offs',
        roles='fit=335 for geometry statistics, ridge fit and joint_id gradients; selection=114 for best epochs and candidate choice; previous calibration=112 used only for frozen supplementary scoring; evaluation=212 and NTU=120 one-pass retrospective diagnostics',
        nn='zero-initialized 12x32 learned joint identities on visible inputs after input block, original recipe 30 epochs per seed',
        geometry='person-symmetric named joint geometry, temporal quantiles over full sequence and thirds, median adjacent change; train-only median/IQR, median-distance RBF kernel ridge lambda .05',
        fusion='softmax(log p_lite + 4 * geometry_ridge_scores); geometry-only softmax(4 * scores); no fit of fusion weights',
        test_report='all planned arms retained; primary contrast development-selected vs frozen legacy; paired main-person bootstrap 2000 repetitions over 26 clusters for six-class accuracy and macro-F1; descriptive uncertainty given historical exposure',
        evaluation='no threshold selection; full-coverage argmax for valid inputs; structurally empty inputs counted as unknown; AUC over valid inputs; positive class means kick or push',
        original={k:sha(BASE/k) for k in ['train.py','models.py','vendor/legacy_backbone.py','EVALUATION_FREEZE.json','manifest.json']+[f'{r}.npz' for r in ROLES]},
        scripts={k:sha(OUT/k) for k in ['experiment.py','geometry.py']})
    if not (OUT/'PROTOCOL.json').exists():
        write('PROTOCOL.json', protocol)
    else:
        frozen = read(OUT/'PROTOCOL.json')
        assert all(v == frozen[k] for k,v in protocol.items() if k!='created_utc')

def probabilities(scores):
    exp = np.exp(scores - scores.max(1, keepdims=True))
    return exp / exp.sum(1, keepdims=True)

def check_mechanism():
    d = data('fit')
    x, s, t = d['x'][:12], d['sid'][:12], d['time'][:12]
    order = [0, 1, 8, 3, 4, 11, 6, 7, 2, 9, 10, 5]
    ck = torch.load(BASE/'runs/legacy_core_17/best.pt', weights_only=True)
    net = Legacy().eval()
    net.load_state_dict(ck['state_dict'])
    with torch.no_grad():
        p = net(x,s,t).softmax(1)
        q = net(x[:,:,:,:,order],s,t).softmax(1)
        diff = float((p-q).abs().max())
        initialized = JointID().eval()
        initialized.base.load_state_dict(net.base.state_dict())
        torch.testing.assert_close(initialized(x,s,t).softmax(1),p,atol=1e-6,rtol=1e-5)
    assert diff < 1e-5
    np.testing.assert_allclose(descriptors(x[0].numpy()),descriptors(x[0].flip(0).numpy()),equal_nan=True)
    write('MECHANISM.json',dict(legacy_wrist_ankle_swap_max_probability_difference=diff, examples=12, zero_embedding_baseline_matches=True, slot_swap_descriptor_check=True))

def fit():
    freeze()
    check_mechanism()
    # Reuse the frozen optimizer, sampler, augmentation and epoch-selection implementation.
    train.OUT = OUT
    train.load = data
    train.create = lambda arm: JointID()
    for seed in SEEDS:
        train.run('joint_id', seed, 30)
    d = data('fit')
    np.savez_compressed(OUT/'geometry.npz', **fit_geometry(d['x'].numpy(), d['y'].numpy()))
    result, _ = score_role('selection')
    chosen = max(ARMS, key=lambda key: result[key]['mean']['macro_f1'])
    weights = {f'runs/joint_id_{s}/best.pt':sha(OUT/f'runs/joint_id_{s}/best.pt') for s in SEEDS}
    weights['geometry.npz'] = sha(OUT/'geometry.npz')
    write('SELECTION_FREEZE.json', dict(chosen=chosen, scores=result, files=weights, protocol_sha256=sha(OUT/'PROTOCOL.json'),created_utc=datetime.now(timezone.utc).isoformat()))
    print('FROZEN',chosen,flush=True)

def score(y, p, valid):
    full = with_unknown(y,p,valid)
    grouped = binary(y,p,valid)
    return dict(acc=full['acc'],macro_f1=full['macro_f1'],precision=grouped['precision'],recall=grouped['recall'],f1=grouped['f1'],auc=grouped['auc_accepted'],normal_fpr=grouped['normal_fpr'],unknown=full['unknown'])

def aggregate(rows):
    return dict(mean={key:float(np.mean([row[key] for row in rows])) for key in rows[0]},
                seeds=rows)

def score_role(role):
    d = data(role)
    y = d['y'].numpy()
    x = d['x'].numpy()
    valid = x[:,:,2].sum((1,2,3))>0
    with np.load(OUT/'geometry.npz') as model:
        geometry = geometry_scores(x,model)
    rows = {a:[] for a in ARMS}
    saved = dict(y=y,valid=valid,geometry_only=probabilities(4*geometry))
    for seed in SEEDS:
        with np.load(BASE/f'runs/legacy_core_{seed}/{role}_predictions.npz') as archived:
            np.testing.assert_array_equal(archived['y'],y)
            original = archived['p']
        net = JointID()
        ck=torch.load(OUT/f'runs/joint_id_{seed}/best.pt',weights_only=True)
        assert ck['protocol_sha256']==sha(OUT/'PROTOCOL.json')
        net.load_state_dict(ck['state_dict'])
        learned = train.predict(net,d)
        predictions = [original,learned]+[probabilities(np.log(p.clip(1e-20))+4*geometry) for p in [original,learned]]
        for arm,p in zip(ARMS,predictions):
            rows[arm].append(score(y,p,valid))
            saved[f'{arm}_{seed}'] = p
    np.savez_compressed(OUT/f'{role}_predictions.npz',**saved)
    result = {a:aggregate(rr) for a,rr in rows.items()}
    result['geometry_only'] = dict(mean=score(y,saved['geometry_only'],valid))
    return result,saved

def interval(chosen, predictions):
    y = predictions['y']
    rows = [r for r in read(BASE/'manifest.json') if r['split']=='evaluation']
    with np.load(BASE/'evaluation.npz') as d:
        assert [r['name'] for r in rows]==d['names'].tolist()
    people = np.array([r['person'] for r in rows])
    groups = [np.flatnonzero(people==k) for k in np.unique(people)]
    rng = np.random.default_rng(20261118)
    values = []
    for _ in range(2000):
        ids=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
        paired=[]
        for s in SEEDS:
            a=train.metrics(y[ids],predictions[f'{chosen}_{s}'][ids])
            b=train.metrics(y[ids],predictions[f'legacy_core_{s}'][ids])
            paired.append([a[k]-b[k] for k in ['acc','macro_f1']])
        values.append(np.mean(paired,axis=0))
    return dict(zip(['acc','macro_f1'],np.quantile(values,[.025,.975],axis=0).T.tolist()))

def evaluate():
    assert not (OUT/'RESULTS.json').exists(), 'Completed scoring already exists.'
    freeze()
    frozen=read(OUT/'SELECTION_FREEZE.json')
    assert frozen['protocol_sha256']==sha(OUT/'PROTOCOL.json')
    assert all(sha(OUT/k)==v for k,v in frozen['files'].items())
    expected=read(BASE/'FILE_SHA256.json')
    for role in ['selection','calibration','evaluation','external_ntu']:
        for s in SEEDS:
            k=f'runs/legacy_core_{s}/{role}_predictions.npz'
            assert sha(BASE/k)==expected[k]
    results=dict(selection=frozen['scores'],chosen=frozen['chosen'])
    for role in ['calibration','external_ntu','evaluation']:
        results[role],predictions=score_role(role)
    results['paired_ci']=interval(frozen['chosen'],predictions)
    write('RESULTS.json',results)
    print('COMPLETE',frozen['chosen'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['fit','evaluate'])
    torch.set_num_threads(4)
    if parser.parse_args().phase=='fit':
        assert not (OUT/'SELECTION_FREEZE.json').exists(), 'Existing decision is frozen.'
        fit()
    else:
        evaluate()
