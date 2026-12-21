import hashlib
import json
import re
import zipfile
from pathlib import Path
import numpy as np
from prepare import OUT,parse

CODES=[51,52,53,55,56,58]
NTU_JOINTS=[4,5,6,8,9,10,12,13,14,16,17,18]
UAV_JOINTS=[5,7,9,6,8,10,11,13,15,12,14,16]
TRAIN={1,2,4,5,8,9,13,14,15,16,17,18,19,25,27,28,31,34,35,38}


def convert(text):
    it=iter(text.splitlines());n=int(next(it));lines=[str(n)]
    for _ in range(n):
        count=int(next(it));lines.append(str(count))
        for _ in range(count):
            next(it);nj=int(next(it));assert nj==25
            joints=np.array([[float(v) for v in next(it).split()] for _ in range(nj)],np.float32)
            out=np.zeros((17,2),np.float32)
            for src,dst in zip(NTU_JOINTS,UAV_JOINTS):
                xy=joints[src,5:7]
                if joints[src,-1]>0 and np.isfinite(xy).all() and np.any(xy!=0):out[dst]=xy
            lines.extend(['0','17']);lines.extend(' '.join(map(str,row)) for row in out)
    return parse('\n'.join(lines))


def main():
    previous=[OUT.parent/'ntu_pretrain_v1/manifest.json',OUT.parent/'transfer_2d_v1/ntu_manifest.json']
    oldrows=[r for p in previous for r in json.loads(p.read_text(encoding='utf-8'))]
    oldnames={Path(r['name']).name for r in oldrows};oldpeople={r['person'] for r in oldrows}
    missing=set((OUT.parent/'ntu_pretrain_v1/missing_skeletons.txt').read_text().split())
    rows=[];xs=[];sids=[];times=[]
    path='G:/pose_uploads/百度网盘/NTU RGB+D 数据集/skeleton/nturgbd_skeletons_s001_to_s017.zip'
    with zipfile.ZipFile(path) as z:
        groups={}
        for name in z.namelist():
            if not name.endswith('.skeleton'):continue
            code=int(re.search(r'A(\d+)',name)[1]);person=int(re.search(r'P(\d+)',name)[1]);camera=int(re.search(r'C(\d+)',name)[1])
            if code not in CODES or person in TRAIN or camera!=2 or Path(name).stem in missing:continue
            assert Path(name).name not in oldnames and person not in oldpeople
            groups.setdefault((person,code),[]).append(name)
        for (person,code),names in sorted(groups.items()):
            name=min(names,key=lambda s:hashlib.sha256(('20261117:'+s).encode()).hexdigest())
            raw=z.read(name);x,sid,t,q=convert(raw.decode())
            rows.append(dict(name=name,person=person,camera=2,target=CODES.index(code),ntu_action=code,sha256=hashlib.sha256(raw).hexdigest(),**q))
            xs.append(x);sids.append(sid);times.append(t)
    np.savez_compressed(OUT/'external_ntu.npz',x=np.stack(xs),sid=np.stack(sids),time=np.stack(times),y=np.array([r['target'] for r in rows]),names=np.array([r['name'] for r in rows]))
    (OUT/'external_manifest.json').write_text(json.dumps(rows,indent=2))
    audit=dict(n=len(rows),class_counts=np.bincount([r['target'] for r in rows],minlength=6).tolist(),people=sorted({r['person'] for r in rows}),
        source=path,sampling='NTU60 official cross-subject test identities, camera 002 only, one sequence per subject and class, minimum SHA256 of seed-prefixed filename, official missing skeleton exclusion',
        overlap_known_prior_names=0,overlap_known_prior_subjects=0,history_scope='disjoint from the two locally recorded NTU training/selection manifests; not a claim that every historical artifact has been certified',
        source_manifests_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in previous},
        conversion='original NTU RGB-plane coordinates columns 5:7, tracking state >0; 12 common joints mapped into fixed UAV parser; same association/scale/resampling rules without retuning',
        all_missing=sum(r['valid_fraction']==0 for r in rows),scope='external fixed-camera cross-dataset diagnostic; no NTU fitting or threshold recalibration; NOT independent aerial evaluation',
        reference_protocol='https://raw.githubusercontent.com/yysijie/st-gcn/master/tools/ntu_gendata.py',
        reference_dataset='https://github.com/shahroudy/NTURGB-D',code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'EXTERNAL_AUDIT.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':main()
