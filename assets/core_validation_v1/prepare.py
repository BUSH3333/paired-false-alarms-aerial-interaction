import collections
import hashlib
import importlib.util
import json
import re
import zipfile
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
CODES = [75,76,77,79,80,83]
JOINTS = [5,7,9,6,8,10,11,13,15,12,14,16]
spec=importlib.util.spec_from_file_location('frozen_association',ROOT/'association_ablation_v1/association.py')
assoc=importlib.util.module_from_spec(spec);spec.loader.exec_module(assoc)

def save(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def parse(text):
    it=iter(text.splitlines());n=int(next(it))
    x=np.zeros((n,2,17,2),np.float32);v=np.zeros((n,2,17),bool);counts=[]
    for t in range(n):
        count=int(next(it));counts.append(count)
        for slot in range(count):
            next(it);nj=int(next(it));assert nj==17
            a=np.array([[float(q) for q in next(it).split()[:2]] for _ in range(nj)],np.float32)
            if slot<2:
                good=np.isfinite(a).all(1)&np.any(a!=0,axis=1)
                x[t,slot]=np.where(good[:,None],a,0);v[t,slot]=good
    _,info=assoc.associate(x,v,counts)
    sid=np.full(n,-1,np.int64);segment=-1;active=False
    for row in info['ledger']:
        t=row['frame']
        if row['reason'] is None:
            if not active:segment+=1
            sid[t]=segment;order=row['mapping'];x[t]=x[t,order];v[t]=v[t,order];active=True
        else:active=False
    lengths=[]
    for sh,hip in [(5,11),(6,12)]:
        good=v[:,:,sh]&v[:,:,hip]
        lengths.extend(np.linalg.norm(x[:,:,sh]-x[:,:,hip],axis=-1)[good].tolist())
    scale=float(np.median(lengths)) if lengths else 0.
    idx=np.rint(np.linspace(0,n-1,32)).astype(int)
    a=x[idx][:,:,JOINTS];mask=v[idx][:,:,JOINTS]
    torso=v[idx][:,:,[5,6,11,12]];tc=x[idx][:,:,[5,6,11,12]]
    valid_frames=(np.array(counts)[idx]==2)&(torso.sum((1,2))>=2)
    center=(tc*torso[...,None]).sum((1,2))/np.maximum(torso.sum((1,2))[:,None],1)
    mask=mask&valid_frames[:,None,None]
    if not np.isfinite(scale) or scale<1e-6:mask[:]=False;scale=1.
    xy=np.clip((a-center[:,None,None])/scale,-10,10)*mask[...,None]
    inp=np.concatenate([xy,mask[...,None]],-1).transpose(1,3,0,2).astype(np.float32)
    return inp,sid[idx],idx.astype(np.float32),dict(native_frames=n,valid_fraction=float(mask.mean()),
        reliable_fraction=float((sid[idx]>=0).mean()),
        linked_fraction=float(((sid>=0) & (sid==np.r_[-1,sid[:-1]]))[idx].mean()),historical_hard_accept=info['accepted'])

def main():
    text=(OUT/'vendor/UAV_README.md').read_text(encoding='utf-8')
    line=text.split('### Cross-Subject-v1')[1].split('### Cross-Subject-v2')[0]
    trainids=set(map(int,re.search(r'IDs of training subjects are (.*?);',line,re.S)[1].split(',')))
    rows=[];xs=[];sids=[];times=[]
    with zipfile.ZipFile('D:/下载/Skeleton.zip（副本）') as z:
        names=sorted(n for n in z.namelist() if re.search(r'A(075|076|077|079|080|083)R',n))
        for name in names:
            raw=z.read(name);x,sid,t,q=parse(raw.decode())
            person=int(re.search(r'P(\d+)',name)[1]);code=int(re.search(r'A(\d+)',name)[1]);day=name.split('_')[-1][:4]
            rows.append(dict(name=name,person=person,day=day,target=CODES.index(code),
                official='train' if person in trainids else 'test',sha256=hashlib.sha256(raw).hexdigest(),**q))
            xs.append(x);sids.append(sid);times.append(t)
    parent={}
    def find(k):
        parent.setdefault(k,k)
        if parent[k]!=k:parent[k]=find(parent[k])
        return parent[k]
    for r in rows:
        if r['official']=='train':parent[find('p'+str(r['person']))]=find('d'+r['day'])
    groups=collections.defaultdict(list)
    for i,r in enumerate(rows):
        if r['official']=='train':groups[find('p'+str(r['person']))].append(i)
    keys=sorted(groups);rng=np.random.default_rng(20261118);target=np.array([.6,.2,.2]);best=None
    totals=np.bincount([r['target'] for r in rows if r['official']=='train'],minlength=6)
    for attempt in range(5000):
        allocation=rng.choice(3,len(keys),p=target);counts=np.zeros((3,6),int)
        for g,role in zip(keys,allocation):counts[role]+=np.bincount([rows[i]['target'] for i in groups[g]],minlength=6)
        if (counts<6).any():continue
        loss=float(((counts-totals[None]*target[:,None])**2/np.maximum(totals,1)).sum())
        if best is None or loss<best[0]:best=(loss,allocation.copy())
    assert best is not None
    for g,role in zip(keys,best[1]):
        for i in groups[g]:rows[i]['split']=['fit','selection','calibration'][role];rows[i]['group']=g
    for r in rows:
        if r['official']=='test':r['split']='evaluation';r['group']='p'+str(r['person'])
    roles=['fit','selection','calibration','evaluation']
    for a in roles:
        for b in roles:
            if a<b:
                assert not {r['person'] for r in rows if r['split']==a}&{r['person'] for r in rows if r['split']==b}
                if 'evaluation' not in [a,b]:assert not {r['day'] for r in rows if r['split']==a}&{r['day'] for r in rows if r['split']==b}
    for r in rows:r['history']='potentially exposed; not certified independent';r['auxiliary_identity']='unavailable'
    hashes=collections.defaultdict(list)
    for i,r in enumerate(rows):hashes[r['sha256']].append(i)
    crossduplicates=[ix for ix in hashes.values() if len({rows[i]['split'] for i in ix})>1]
    assert not crossduplicates
    data=dict(x=np.stack(xs),sid=np.stack(sids),time=np.stack(times),y=np.array([r['target'] for r in rows]))
    for role in roles:
        ids=np.array([i for i,r in enumerate(rows) if r['split']==role]);np.savez_compressed(OUT/(role+'.npz'),**{k:v[ids] for k,v in data.items()},names=np.array([rows[i]['name'] for i in ids]))
    counts={role:dict(n=sum(r['split']==role for r in rows),classes=np.bincount([r['target'] for r in rows if r['split']==role],minlength=6).tolist(),
        people=sorted({r['person'] for r in rows if r['split']==role}),days=sorted({r['day'] for r in rows if r['split']==role})) for role in roles}
    save('manifest.json',rows)
    save('DATA_AUDIT.json',dict(splits=counts,official_train_components=len(keys),cross_split_exact_duplicates=crossduplicates,
        certified_independent=0,scope='fresh training-isolated retrospective evaluation; historical exposure and co-actor identities unresolved',
        evaluation_shared_days=sorted(set(counts['evaluation']['days'])&set(sum([counts[k]['days'] for k in roles[:-1]],[]))),
        preprocessing='pair-centered 2D coordinates / clip median torso scale, same inputs for all arms; original frozen association provides local segment IDs; no test-dependent statistics',
        legacy_sources_unchanged=True))
    print(json.dumps(counts,indent=2),flush=True)

if __name__=='__main__':main()
