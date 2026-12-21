"""Check the archived external-input examples against all recorded predictions using the original batching."""
from pathlib import Path
import sys,os,csv,json,hashlib,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import torch
torch.set_num_threads(1)
root=Path(r'E:\佟柏杭\ 根目录\ST-GCN-Lite航拍双人交互\论文数据复现包')
assets=root/'assets'
work=Path(__file__).parent
aero=Path(r'C:\Users\gentle cat\Documents\ChatGPT\无人机\experiments\aeriform_external')
ok=assets/'okutama_review'
sys.path[:0]=[str(assets/p) for p in ['interaction_temporal_v1','action_geometry_v1','core_validation_v1','okutama_review']]+[str(aero)]
import prepare,train,run as fusion,cohort,cohort_ok
from experiment import JointID
from score_ok import serialize
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def csvrows(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
assert (aero/'frame_labels.zip').is_file()
assert sha(aero/'cohort.json')==read(assets/'aeriform_review/protocol.json')['cohort_sha256']
seeds=(17,42,2026)
names=['踢人','推人','拍背','拥抱','递物','握手']
pins=read(ok/'model_hashes.json')
for f,h in pins.items():assert sha(assets/f)==h,f
all_results={'classes':names,'seeds':list(seeds),'sha256':pins,'clips':{},'checks':{}}
networks=[]
for seed in seeds:
    net=JointID()
    ckpt=torch.load(assets/f'action_geometry_v1/runs/joint_id_{seed}/best.pt',weights_only=True,map_location='cpu')
    net.load_state_dict(ckpt['state_dict'])
    networks.append(net)
def run_group(name,records,annotations,arrays,expected,examples):
    assert len(arrays)==len(records)==len(expected)==len(annotations)
    batch=[prepare.parse(serialize(arr)) for arr in arrays]
    xx,sid,time=[np.stack([x[j] for x in batch]) for j in range(3)]
    valid=xx[:,:,2].any((1,2,3))
    ts=dict(x=torch.tensor(xx),sid=torch.tensor(sid),time=torch.tensor(time),y=torch.zeros(len(xx),dtype=torch.long))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        features=dict(zip(('geom','part','series'),map(np.stack,zip(*(fusion.describe(i) for i in xx)))))
    with np.load(assets/'interaction_temporal_v1/run/model561.npz') as m:g=fusion.predict(features,m)['old_part_time']
    with torch.no_grad():
        probs=np.stack([fusion.prob(np.log(train.predict(net,ts).clip(1e-20))+4*g) for net in networks])
    labels=probs.argmax(-1)
    labels[:,~valid]=-1
    np.testing.assert_allclose(probs.sum(-1),1,atol=1e-10)
    for i,item in enumerate(records):
        assert all(str(v)==annotations[i][k] for k,v in item.items()),(i,item)
        assert float(annotations[i]['q'])==float((sid[i]>=0).mean())
        assert str(valid[i])==annotations[i]['valid']
    np.testing.assert_array_equal(labels,np.array(expected).T)
    print(name,'checked',len(records),'clips,',len(records)*3,'predictions, valid',int(valid.sum()),flush=True)
    all_results['checks'][name]={'total_clips':len(records),'valid_clips':int(valid.sum()),'predictions_checked':int(labels.size),'differences':0}
    for i in examples:
        cl=records[i];raw=arrays[i]
        viscount=xx[i,:,2].sum(-1).T.astype(int)
        both=(viscount>0).all(1)
        rows=[dict(position=j+1,frame=cl['a']+int(time[i,j]),joints=viscount[j].tolist(),local_id=int(sid[i,j]),raw_12_per_person=(raw[int(time[i,j])][:,prepare.JOINTS,:]!=0).any(-1).sum(-1).tolist()) for j in range(32)]
        score=probs[:,i].tolist() if valid[i] else None
        info=dict(source=cl,labels=labels[:,i].tolist(),probabilities=score,q=float((sid[i]>=0).mean()),both=int(both.sum()),frames=rows,raw_both=int((raw!=0).any((2,3)).all(1).sum()))
        all_results['clips'][name+'_'+str(i)]=info
        print(name,i,cl,info['labels'],info['q'],info['both'],[a for a in rows if a['frame'] in (1222,1303,1341,1039,1070)],flush=True)
    (work/'外部片段重放.json').write_text(json.dumps(all_results,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
aeroclips=read(aero/'cohort.json')
aerorows=csvrows(assets/'aeriform_review/predictions.csv')
assert aerorows==csvrows(aero/'predictions.csv')
run_group('Aeriform',aeroclips,aerorows,[np.load(aero/f'skeletons/{i}.npy') for i in range(len(aeroclips))],[[int(row[f'561_old_part_time_{s}']) for s in seeds] for row in aerorows],[32,34])
okclips=read(ok/'clips.json')
for name,arr,ref in [('Okutama_original',ok/'poses.npz',ok/'scores.csv'),('Okutama_RTM',assets/'frontend_check/old_rtm.npz',root/'运行结果/20261210_085217_aad18d/前端对照/old_rtm/scores.csv')]:
    review=csvrows(ref)
    with np.load(arr) as data:
        arrays=[data[str(i)] for i in range(len(okclips))]
    run_group(name,okclips,review,arrays,[[int(row[str(s)]) for s in seeds] for row in review],[18])
# Check labels for each raw frame of each featured event, keeping the original annotation file numbering.
for i in [32,34]:
    cl=aeroclips[i];ann=cohort.annotations(cohort.ROOT/cl['video'])
    for f in range(cl['a'],cl['b']+1):
        file=ann/f'{f}.txt'
        assert file.read_bytes()==cohort.annotation_cache().read(file.relative_to(cohort.ROOT).as_posix())
        assert (cl['label'],cl['i'],cl['j']) in cohort.pairs(cohort.boxes(file)),f
    print('Checked Aeriform all frames for clip',i,flush=True)
cl=okclips[18]
orig=ok/'raw/TestSetFrames'
tracks=cohort_ok.read_tracks(orig,cl['video'])
assert {k:v for k,v in cl.items() if k!='video'} in list(cohort_ok.eligible(tracks))
hashes=read(ok/'raw_sha256.json')
for f in range(cl['a'],cl['b']+1):
    assert all(tracks[f][cl[k]][0]==cl['label'] for k in ('i','j'))
    filename=cohort_ok.image_path(orig,cl['video'],f)
    assert sha(filename)==hashes[filename.relative_to(ok/'raw').as_posix()]
all_results['raw_annotations_verified']=True
(work/'外部片段重放.json').write_text(json.dumps(all_results,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
print('Original labels and event boundaries verified.',flush=True)

