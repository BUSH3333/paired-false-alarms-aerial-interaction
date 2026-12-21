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

import contextlib,shutil
sys.path[:0]=[str(ROOT/'action_geometry_v1'),str(BASE)]
import torch,train
from experiment import JointID
torch.set_num_threads(4)
hist=ROOT/'action_geometry_v1'
run_dir=Path(tempfile.mkdtemp(prefix='body_',dir=TEMP))
shutil.copyfile(hist/'PROTOCOL.json',run_dir/'PROTOCOL.json')
train.OUT=run_dir
def inputs(role):
    with np.load(TEMP/f'{role}.npz') as v:
        return {k:torch.from_numpy(v[k]) for k in ['x','sid','time','y']}
train.load=inputs
train.create=lambda arm:JointID()
scores={}
for seed in (17,42,2026):
    print('started seed',seed,flush=True)
    with (run_dir/f'{seed}.log').open('w') as log,contextlib.redirect_stdout(log):
        train.run('joint_id',seed,30)
    original=hist/'runs'/f'joint_id_{seed}'
    new=run_dir/'runs'/f'joint_id_{seed}'
    def weights(d):return torch.load(d/'best.pt',weights_only=True)['state_dict']
    a,b=weights(original),weights(new)
    differences=[float((a[k]-b[k]).abs().max()) for k in a]
    old,newhist=read(original/'history.json'),read(new/'history.json')
    error=max(abs(x[k]-y[k]) for x,y in zip(old,newhist) for k in ['train_loss','selection_macro_f1','selection_acc'])
    net=JointID();net.load_state_dict(b);prediction=train.predict(net,inputs('evaluation'))
    with np.load(hist/'evaluation_predictions.npz') as f: prior=f[f'joint_id_{seed}']
    scores[str(seed)]={'epochs':len(newhist),'new_best_epoch':read(new/'DONE.json')['best_epoch'],'previous_best_epoch':read(original/'DONE.json')['best_epoch'],'max_weight_diff':max(differences),'max_history_metric_diff':error,'max_probability_diff':float(np.abs(prediction-prior).max()),'changed_clip_labels':int((prediction.argmax(1)!=prior.argmax(1)).sum())}
    save(OUT/'body_retraining.json',scores)
    print(seed,scores[str(seed)],flush=True)

