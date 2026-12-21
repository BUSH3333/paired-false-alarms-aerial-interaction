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

with np.load(TEMP/'fresh_evaluation.npz') as z:
    d={k:z[k] for k in ('y','person','561_pool','335_old','561_old_part_time','q')}
y=d['y']
persons,idx=np.unique(d['person'],return_inverse=True)
w=np.random.default_rng(20261130).multinomial(len(persons),np.full(len(persons),1/len(persons)),10000)
pred=d['561_pool'][0].argmax(-1)
def ci(num,den):
    top=np.bincount(idx[num],minlength=len(persons))
    bottom=np.bincount(idx[den],minlength=len(persons))
    return np.percentile(100*(w@top)/(w@bottom),[2.5,97.5]).tolist()
res={'n_subjects':len(persons),'draws':len(w),'seed':20261130,'ensemble_correct':int((pred==y).sum()),'ensemble_recalled':int(((pred<2)&(y<2)).sum()),'ensemble_fp':int(((pred<2)&(y>=2)).sum()),'ensemble_fpr_descriptive_ci_points':ci((pred<2)&(y>=2),y>=2),'ensemble_recall_descriptive_ci_points':ci((pred<2)&(y<2),y<2),'selection_aware':False}
save(OUT/'budget_check.json',res);print(res)

