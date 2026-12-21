"""Prespecified normal actions outside the six training labels. No model fitting."""
from pathlib import Path
import argparse,hashlib,json,re,csv,sys,warnings,zipfile,os
import torch,numpy as np
def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def digest(b):return hashlib.sha256(b).hexdigest()
def main():
    parser=argparse.ArgumentParser(description=__doc__);base=Path(__file__).resolve().parents[1]/'assets';parser.add_argument('--assets',type=Path,default=base);parser.add_argument('--source',type=Path);parser.add_argument('--out',type=Path);parser.add_argument('--full-archive',type=Path)
    args=parser.parse_args();assets=args.assets;src=args.source or assets/'frontend_check';out=args.out or Path(os.environ['PAPER_RUN_DIR'])/'新增正常动作';out.mkdir(exist_ok=True,parents=True)
    protocol=load(src/'normal_protocol.json');names=dict(zip(protocol['codes'],protocol['labels']));old=load(assets/'core_validation_v1/manifest.json');test=[r for r in old if r['split']=='evaluation']
    rd=(assets/'core_validation_v1/vendor/UAV_README.md').read_text(encoding='utf8').split('### Cross-Subject-v1')[1].split('### Cross-Subject-v2')[0]
    trainids=set(map(int,re.search(r'IDs of training subjects are (.*?);',rd,re.S)[1].split(',')))
    sys.path[:0]=[str(assets/d) for d in ('interaction_temporal_v1','action_geometry_v1','core_validation_v1')]
    import prepare,run as fusion,train
    from experiment import JointID
    torch.set_num_threads(3)
    rows=[];xs=[];seq=[];times=[]
    archive=src/'additional_normals.zip';rawfiles={}
    with zipfile.ZipFile(args.full_archive or archive) as z:
        for path in sorted(z.namelist()):
            m=re.fullmatch(r'Skeleton/P(\d+).*A(\d+)R\d+_(\d{4})\d+\.txt',path)
            if not m:continue
            person,code,day=int(m[1]),int(m[2]),m[3]
            if person in trainids or code not in names:continue
            raw=z.read(path);rawfiles[path]=raw;x,seg,t,info=prepare.parse(raw.decode('utf8'))
            rows.append(dict(path=path,sha256=digest(raw),person=person,day=day,code=code,action=names[code],q=info['reliable_fraction'],valid=bool(x[:,2].any())));xs.append(x);seq.append(seg);times.append(t)
    if args.full_archive:
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for name,raw in rawfiles.items():z.writestr(name,raw)
    assert rows and not set(r['path'] for r in rows)&{r['name'] for r in old}
    assert not set(r['sha256'] for r in rows)&{r['sha256'] for r in old}
    x=np.stack(xs);ts=dict(x=torch.tensor(x),sid=torch.tensor(np.stack(seq)),time=torch.tensor(np.stack(times)),y=torch.zeros(len(rows),dtype=torch.long))
    pins=load(assets/'okutama_review/model_hashes.json')
    def checked(key):
        path=assets/key;assert digest(path.read_bytes())==pins[key];return path
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        feats=dict(zip(('geom','part','series'),map(np.stack,zip(*(fusion.describe(a) for a in x)))))
    with np.load(checked('interaction_temporal_v1/run/model561.npz')) as m:g=fusion.predict(feats,m)['old_part_time']
    valid=np.array([r['valid'] for r in rows]);low=np.array([r['q']<.5 for r in rows]);persons=np.array([r['person'] for r in rows]);codes=np.array([r['code'] for r in rows]);flags=[]
    for seed in (17,42,2026):
        net=JointID();net.load_state_dict(torch.load(checked(f'action_geometry_v1/runs/joint_id_{seed}/best.pt'),weights_only=True,map_location='cpu')['state_dict'])
        with torch.no_grad():p=train.predict(net,ts)
        pred=fusion.prob(np.log(p.clip(1e-20))+4*g).argmax(-1);pred[~valid]=-1;flags.append((pred>=0)&(pred<2))
        for r,y in zip(rows,pred):r[str(seed)]=int(y)
    flags=np.stack(flags)
    def groups(mask):
        result=[]
        for strata in (low,~low):
            use=strata&mask;judge=use&valid
            result.append([int(use.sum()),int(judge.sum()),int(flags[:,judge].sum()),int(3*judge.sum()),int(flags[:,judge].any(0).sum())])
        return result
    overall=groups(np.ones(len(rows),bool));by_action={name:groups(codes==code) for code,name in names.items()}
    unique=np.unique(persons);units=np.array([groups(persons==p) for p in unique])
    draws=np.random.default_rng(20261205).multinomial(len(unique),np.full(len(unique),1/len(unique)),10000)
    fps=draws@units[:,:,2];den=draws@units[:,:,3];ok=(den>0).all(1)
    gaps=100*(fps[ok,0]/den[ok,0]-fps[ok,1]/den[ok,1]);lo,hi=np.percentile(gaps,[2.5,97.5])
    def overlap(source):
        osub={r['person'] for r in source};od={r['day'] for r in source}
        return {'主参与者重合':len(set(persons)&osub),'日期编码重合':len({r['day'] for r in rows}&od),'日期重合片段':sum(r['day'] in od for r in rows)}
    result=dict(n=len(rows),unknown=int((~valid).sum()),distinct_hashes=len(set(r['sha256'] for r in rows)),persons=len(unique),days=len({r['day'] for r in rows}),overlap212=overlap(test),overlap773=overlap(old),overall=overall,by_action=by_action,gap_pp=100*(overall[0][2]/overall[0][3]-overall[1][2]/overall[1][3]),ci95=[float(lo),float(hi)],valid_draws=int(ok.sum()))
    src_ref=src/'normal_counts.json'
    if src_ref.exists():assert load(src_ref)==result
    (out/'normal_counts.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    with (out/'predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
