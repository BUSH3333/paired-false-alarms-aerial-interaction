"""Positive control of model execution on an archived, classifiable Aeriform event."""
from pathlib import Path
import sys,os,json,csv,hashlib
P=Path(__file__).parent
import cv2,numpy as np,torch
import argparse
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aeriform-experiment',type=Path,required=True)
    parser.add_argument('--assets',type=Path,default=P.parent)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    os.environ['YOLO_OFFLINE']='true';os.environ['YOLO_CONFIG_DIR']=str(args.out/'config')
    torch.set_num_threads(3);cv2.setNumThreads(2)
    sys.path.insert(0,str(args.aeriform_experiment))
    import cohort
    from ultralytics import YOLO
    from score_ok import extract,serialize,sha
    cfg=json.loads((args.assets/'aeriform_review/protocol.json').read_text(encoding='utf8'));assert sha(args.weights)==cfg['sha256']
    old=list(csv.DictReader((args.aeriform_experiment/'predictions.csv').open(encoding='utf-8-sig')))
    idx=max(range(len(old)),key=lambda i:float(old[i]['q']))
    clip=json.loads((args.aeriform_experiment/'cohort.json').read_text(encoding='utf8'))[idx]
    video=cohort.ROOT/clip['video'];cap=cv2.VideoCapture(str(video));cap.set(cv2.CAP_PROP_POS_FRAMES,clip['a'])
    recording=cohort.annotations(video);tracks={}
    for t in range(clip['a'],clip['b']+1):
        tracks[t]={person:(label,(x,y,x+w,y+h)) for label,person,x,y,w,h in cohort.boxes(recording/f'{t}.txt')}
    def next_image(t):
        ok,im=cap.read();assert ok
        return im
    arr=extract(YOLO(str(args.weights)),None,clip,tracks,cfg,frame_reader=next_image)
    cap.release()
    sys.path[:0]=[str(args.assets/d) for d in ('interaction_temporal_v1','action_geometry_v1','core_validation_v1')]
    import prepare,train,run as fusion
    from experiment import JointID
    x,sid,time,meta=prepare.parse(serialize(arr))
    q=meta['reliable_fraction'];assert float(q)==float(old[idx]['q'])
    X=torch.tensor(x[None]);ts=dict(x=X,sid=torch.tensor(sid[None]),time=torch.tensor(time[None]),y=torch.zeros(1,dtype=torch.long))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        features={k:v[None] for k,v in zip(('geom','part','series'),fusion.describe(x))}
    with np.load(args.assets/'interaction_temporal_v1/run/model561.npz') as m:g=fusion.predict(features,m)['old_part_time']
    got=[]
    for seed in (17,42,2026):
        net=JointID();net.load_state_dict(torch.load(args.assets/f'action_geometry_v1/runs/joint_id_{seed}/best.pt',weights_only=True,map_location='cpu')['state_dict'])
        with torch.no_grad():p=train.predict(net,ts)
        got.append(int(fusion.prob(np.log(p.clip(1e-20))+4*g).argmax(-1)[0]))
    result={'archived_clip_id':idx,'video':clip['video'],'frames':[clip['a'],clip['b']],'selection':'maximum archived q, known positive control for dual-person input','recomputed_q':float(q),'both_people_frames':int((arr!=0).any((2,3)).all(1).sum()),'predicted_classes':got,'matches_archive':got==[int(old[idx][f'561_old_part_time_{s}']) for s in (17,42,2026)]}
    assert result['matches_archive']
    (args.out/'control.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(result)
if __name__=='__main__':main()
