"""Rebuild Okutama poses and scores with the frozen Aeriform annotated-box workflow."""
from pathlib import Path
import argparse, csv, hashlib, json, os, sys, warnings
from itertools import permutations
import numpy as np
import torch
from cohort_ok import P, read_tracks, image_path
SEEDS=(17,42,2026)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def overlap(a,b):
    size=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return size/max(1,(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-size)
def extract(model,raw,c,tracks,config,frame_reader=None):
    import cv2
    coordinates=np.zeros((c['b']-c['a']+1,2,17,2),np.float32)
    for start in range(c['a'],c['b']+1,8):
        images=[];records=[]
        for t in range(start,min(start+8,c['b']+1)):
            if frame_reader is None:
                fp=image_path(raw,c['video'],t)
                img=cv2.imdecode(np.fromfile(fp,dtype=np.uint8),cv2.IMREAD_COLOR);assert img.shape[:2]==(720,1280)
            else:
                img=frame_reader(t)
            ref=np.array([tracks[t][i][1] for i in (c['i'],c['j'])])
            pad=.35*(ref[:,2:]-ref[:,:2]).max()
            origin=np.maximum(0,np.floor(ref[:,:2].min(0)-pad)).astype(int)
            end=np.minimum(img.shape[1::-1],np.ceil(ref[:,2:].max(0)+pad)).astype(int)
            images.append(img[origin[1]:end[1],origin[0]:end[0]].copy());records.append((t,ref,origin))
        predictions=model.predict(images,conf=config['box_conf'],imgsz=config['imgsz'],device='cpu',verbose=False,agnostic_nms=True)
        for (t,ref,origin),r in zip(records,predictions,strict=True):
            if not len(r.boxes):continue
            boxes=r.boxes.xyxy.cpu().numpy()+np.tile(origin,2)
            ious=np.array([[overlap(a,b) for b in boxes] for a in ref])
            choices=permutations(range(len(boxes)),2) if len(boxes)>1 else [(0,-1),(-1,0)]
            best=max(choices,key=lambda x:sum(ious[i,j] for i,j in enumerate(x) if j>=0))
            for i,j in enumerate(best):
                if j<0 or ious[i,j]<.15:continue
                points=r.keypoints.data[j].cpu().numpy()[config['coco17_from_18']]
                coordinates[t-c['a'],i]=np.where(points[:,2:3]>=config['joint_conf'],points[:,:2]+origin,0)
    return coordinates
def serialize(coords):
    lines=[str(len(coords))]
    for t in coords:
        bodies=[b for b in t if np.any(b)]
        lines.append(str(len(bodies)))
        for b in bodies:
            lines+=['0','17'];lines.extend(f'{x} {y}' for x,y in b)
    return '\n'.join(lines)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=P.parent)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--raw',type=Path,default=P/'raw/TestSetFrames')
    parser.add_argument('--weights',type=Path,help='If supplied, re-extract all poses from the original video frames.')
    parser.add_argument('--cohort-dir',type=Path,default=P,help='Directory containing frozen cohort and reviewed protocol.')
    parser.add_argument('--poses',type=Path,help='Archived alternate pose estimates for the same cohort.')
    args=parser.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(3)
    sys.path[:0]=[str(args.assets/d) for d in ('interaction_temporal_v1','action_geometry_v1','core_validation_v1')]
    import prepare, run as fusion, train
    from experiment import JointID
    cfg=json.loads((args.assets/'aeriform_review/protocol.json').read_text(encoding='utf8'))
    decision=json.loads((args.cohort_dir/'review.json').read_text(encoding='utf-8-sig'))
    assert sha(args.cohort_dir/'clips.json')==decision['cohort_sha256'] and sha(args.cohort_dir/'protocol_ok.json')==decision['protocol_sha256']
    clips=json.loads((args.cohort_dir/'clips.json').read_text(encoding='utf8'))
    use=[i for i in range(len(clips)) if str(i) not in decision['exclude']]
    pins=json.loads((P/'model_hashes.json').read_text(encoding='utf8'))
    def checked(name):
        path=args.assets/name
        if sha(path)!=pins[name]:raise ValueError('Model hash mismatch: '+name)
        return path
    if args.weights:
        import cv2
        cv2.setNumThreads(2)
        os.environ['YOLO_CONFIG_DIR']=str(args.out/'config');os.environ['YOLO_OFFLINE']='true'
        from ultralytics import YOLO
        assert sha(args.weights)==cfg['sha256'];model=YOLO(str(args.weights))
        tracks={v:read_tracks(args.raw,v) for v in {clips[i]['video'] for i in use}}
        coords={str(i):extract(model,args.raw,clips[i],tracks[clips[i]['video']],cfg) for i in use}
        np.savez_compressed(args.out/'poses.npz',**coords)
    else:
        with np.load(args.poses or (args.cohort_dir/'poses.npz')) as data:coords={str(i):data[str(i)] for i in use}
    batch=[prepare.parse(serialize(coords[str(i)])) for i in use]
    x,sid,time=[np.stack([item[j] for item in batch]) for j in range(3)]
    ts=dict(x=torch.tensor(x),sid=torch.tensor(sid),time=torch.tensor(time),y=torch.zeros(len(x),dtype=torch.long))
    valid=x[:,:,2].any((1,2,3));q=np.array([item[3]['reliable_fraction'] for item in batch])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        features=dict(zip(('geom','part','series'),map(np.stack,zip(*(fusion.describe(a) for a in x)))))
    with np.load(checked('interaction_temporal_v1/run/model561.npz')) as m:g=fusion.predict(features,m)['old_part_time']
    predictions=[]
    for seed in SEEDS:
        net=JointID();net.load_state_dict(torch.load(checked(f'action_geometry_v1/runs/joint_id_{seed}/best.pt'),weights_only=True,map_location='cpu')['state_dict'])
        with torch.no_grad():p=train.predict(net,ts)
        labels=fusion.prob(np.log(p.clip(1e-20))+4*g).argmax(-1)
        labels[~valid]=-1;predictions.append(labels)
    with (args.out/'scores.csv').open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.writer(file);writer.writerow(['id','video','label','i','j','a','b','q','valid',*map(str,SEEDS)])
        for k,i in enumerate(use):
            c=clips[i];writer.writerow([i,*[c[j] for j in ('video','label','i','j','a','b')],float(q[k]),bool(valid[k]),*[int(x[k]) for x in predictions]])
    print(len(use),'eligible, groups (n, valid, false alarms, distinct clips ever):')
    pred=np.stack(predictions)
    for group in (q<.5,q>=.5):
        hits=(pred[:,group]>=0)&(pred[:,group]<2)
        print(int(group.sum()),int(valid[group].sum()),int(hits.sum()),int(hits.any(0).sum()))
if __name__=='__main__':main()
