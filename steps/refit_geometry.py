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

sys.path.insert(0,str(ROOT/'interaction_temporal_v1'))
from run import train_phase, ARMS
from tempfile import mkdtemp
refit=Path(mkdtemp(prefix='fit_',dir=TEMP))
train_phase(refit)
archive=ROOT/'interaction_temporal_v1/run'
diffs={}
for name in ['oof_predictions.npz','model335.npz','model561.npz']:
 with np.load(archive/name) as a,np.load(refit/name) as b:
  assert set(a.files)==set(b.files)
  errors=[]
  for key in a.files:
   if a[key].dtype.kind in 'f': 
    np.testing.assert_allclose(a[key],b[key],atol=1e-7,rtol=1e-7)
    errors.append(float(np.max(np.abs(a[key]-b[key]))))
   else:np.testing.assert_array_equal(a[key],b[key])
  diffs[name]=max(errors,default=0)
choice=read(refit/'CHOICE.json')
save(OUT/'geometry_checks.json',{'max_error':diffs,'selected':choice['chosen'],'oof_metrics':{k:choice['pooled'][k]['macro_f1'] for k in ARMS}})


# Refit the push specialist on the six original folds and recalibrate its threshold.
sys.path.insert(0, str(ROOT / 'push_recovery_v1'))
import study
push_out = OUT / '推人复判重拟合'
study.main(push_out)
frozen = ROOT / 'push_recovery_v1' / 'run'
np.testing.assert_allclose(read(push_out/'freeze.json')['threshold'], read(frozen/'freeze.json')['threshold'], atol=1e-9)
with np.load(push_out/'specialist335.npz') as new, np.load(frozen/'specialist335.npz') as old:
    assert set(new.files) == set(old.files)
    for key in old.files:
        np.testing.assert_allclose(new[key], old[key], rtol=1e-7, atol=1e-7)
print('推人复判器与冻结阈值已重新拟合并核对', flush=True)
