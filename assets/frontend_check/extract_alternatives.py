"""Rebuild pose inputs for both Okutama cohorts without training or changing action models."""
import argparse, hashlib, json, os, sys
from pathlib import Path
import numpy as np
import cv2
P=Path(__file__).resolve().parent

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def topdown(model,image,box):
    # Published 192x256 top-down affine, RGB/ImageNet normalization and SimCC decoding.
    center=(box[:2]+box[2:])/2
    w,h=(box[2:]-box[:2])*1.25
    w=max(w,h*192/256)
    scale=192/w
    affine=np.array([[scale,0,96-scale*center[0]],[0,scale,128-scale*center[1]]],np.float32)
    crop=cv2.warpAffine(image,affine,(192,256),flags=cv2.INTER_LINEAR)
    rgb=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb-=np.array([123.675,116.28,103.53],np.float32)
    rgb/=np.array([58.395,57.12,57.375],np.float32)
    model.setInput(np.ascontiguousarray(rgb.transpose(2,0,1)[None]))
    hx,hy=model.forward(['simcc_x','simcc_y'])
    assert hx.shape==(1,17,384) and hy.shape==(1,17,512)
    conf=np.minimum(hx.max(-1),hy.max(-1))[0]
    locations=np.column_stack([hx[0].argmax(-1),hy[0].argmax(-1)]).astype(np.float32)/2
    xy=(locations-np.array([96,128]))/scale+center
    return np.where(conf[:,None]>=.5,xy,0).astype(np.float32)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=P.parent)
    parser.add_argument('--rtmpose',type=Path,default=P/'rtmpose-m.onnx')
    parser.add_argument('--original',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    os.environ['YOLO_CONFIG_DIR']=str(args.out/'config');os.environ['YOLO_OFFLINE']='true'
    ok=args.assets/'okutama_review';sys.path.insert(0,str(ok))
    from cohort_ok import read_tracks,image_path
    from score_ok import extract
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(3);cv2.setNumThreads(2)
    proto=json.loads((P/'protocol_ok.json').read_text(encoding='utf8'))
    cfg=json.loads((args.assets/'aeriform_review/protocol.json').read_text(encoding='utf8'))
    assert digest(args.rtmpose)==proto['rtmpose_onnx_sha256']
    assert digest(args.original)==cfg['sha256']
    rt=cv2.dnn.readNetFromONNX(np.fromfile(args.rtmpose,np.uint8));base=YOLO(str(args.original))
    for group,root,raw in [('new',P,P/'raw/TrainSetFrames'),('old',ok,ok/'raw/TestSetFrames')]:
        clips=json.loads((root/'clips.json').read_text(encoding='utf8'))
        review=json.loads((root/'review.json').read_text(encoding='utf-8-sig'))
        assert digest(root/'clips.json')==review['cohort_sha256'] and digest(root/'protocol_ok.json')==review['protocol_sha256']
        use=[(i,c) for i,c in enumerate(clips) if str(i) not in review['exclude']]
        rtmp={};orig={};tracks={v:read_tracks(raw,v) for v in {c['video'] for i,c in use}}
        for i,c in use:
            v=c['video'];frames=[]
            for t in range(c['a'],c['b']+1):
                img=cv2.imdecode(np.fromfile(image_path(raw,v,t),np.uint8),cv2.IMREAD_COLOR)
                assert img.shape[:2]==(720,1280)
                frames.append([topdown(rt,img,np.array(tracks[v][t][j][1])) for j in (c['i'],c['j'])])
            rtmp[str(i)]=np.array(frames)
            if group=='new':orig[str(i)]=extract(base,raw,c,tracks[v],cfg)
        np.savez_compressed(args.out/(group+'_rtm.npz'),**rtmp)
        if orig:np.savez_compressed(args.out/'new_original.npz',**orig)
        print(group,len(use),'clips processed',flush=True)
if __name__=='__main__':main()
