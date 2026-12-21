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

import zipfile, re
sys.path.insert(0,str(BASE))
from prepare import parse, CODES
from prepare_external import convert, CODES as NCODES
roles=['evaluation','external_ntu','calibration','selection','fit']
allrows=read(BASE/'manifest.json')
splitspec=(BASE/'vendor/UAV_README.md').read_text(encoding='utf8').split('### Cross-Subject-v1')[1].split('### Cross-Subject-v2')[0]
trainids=set(map(int,re.search(r'IDs of training subjects are (.*?);',splitspec,re.S)[1].split(',')))
train=[r for r in allrows if r['split']!='evaluation'];test=[r for r in allrows if r['split']=='evaluation']
assert not {r['sha256'] for r in train}&{r['sha256'] for r in test}
assert not {r['person'] for r in train}&{r['person'] for r in test}
raw={'shared_dates':sorted({r['day'] for r in train}&{r['day'] for r in test}),'splits':{}}
linked_names=[]
linked_values=[]
for role in roles:
 external=role=='external_ntu'
 rows=read(BASE/'external_manifest.json') if external else [r for r in allrows if r['split']==role]
 zp=KIT / 'raw' / ('ntu120.zip' if external else 'uav773.zip')
 blocks={k:[] for k in ('x','sid','time','y','names')}
 with zipfile.ZipFile(zp) as z:
  if not external:assert {n for n in z.namelist() if re.search(r'A(075|076|077|079|080|083)R',n)}=={r['name'] for r in allrows}
  for row in rows:
   name=row['name'];content=z.read(name)
   assert hashlib.sha256(content).hexdigest()==row['sha256']
   label=(NCODES if external else CODES).index(int(re.search(r'A(\d+)',name)[1]))
   assert row['person']==int(re.search(r'P(\d+)',name)[1]) and label==row['target']
   if not external:assert (row['person'] in trainids)==(role!='evaluation')
   x,sid,time,diagnostics=(convert if external else parse)(content.decode())
   if role=='evaluation':
    linked_names.append(name)
    linked_values.append(diagnostics['linked_fraction'])
   for key in ('native_frames','reliable_fraction','valid_fraction'): assert diagnostics[key]==row[key]
   for key,val in zip(blocks,(x,sid,time,label,name)):blocks[key].append(val)
 rebuilt={k:np.asarray(v) for k,v in blocks.items()}
 with np.load(BASE/(role+'.npz')) as previous:
  for k,v in rebuilt.items():np.testing.assert_array_equal(v,previous[k])
 np.savez_compressed(TEMP/(role+'.npz'),**rebuilt)
 raw['splits'][role]={'n':len(rows),'people':len({r['person'] for r in rows}),'classes':np.bincount(rebuilt['y'],minlength=6).tolist(),'raw_archive':zp.relative_to(KIT).as_posix(),'checked_raw_sha256':len(rows),'input_elements_all_equal':True,'source_cache_sha256':sha(BASE/(role+'.npz'))}
 print(role,len(rows),'raw hashes, labels, coordinates, masks, segment IDs and timestamps matched',flush=True)
np.savez(TEMP/'linked_fraction.npz',names=np.asarray(linked_names),q=np.asarray(linked_values))
save(OUT/'raw_checks.json',raw)
