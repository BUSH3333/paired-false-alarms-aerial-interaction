"""Build an auditable archive of pose detector outputs on the validation images."""
import argparse,gzip,hashlib,json,math,os
from pathlib import Path
import cv2,numpy as np,torch
P=Path(__file__).resolve().parent

def sha(data): return hashlib.sha256(data).hexdigest()

def infer(net,pending,cfg):
    images=[row[0] for row in pending]
    pred=net.predict(images,imgsz=cfg['image_size'],conf=cfg['box_conf'],iou=cfg['nms_iou'],rect=cfg['rect'],agnostic_nms=cfg['agnostic_nms'],max_det=300,device='cpu',verbose=False,augment=False)
    for (_,origin,store),r in zip(pending,pred,strict=True):
        if not len(r.boxes):continue
        boxes=r.boxes.xyxy.cpu().numpy();points=r.keypoints.data.cpu().numpy();assert points.shape[1:]==(18,3)
        ix=[cfg['map_to_coco17'][j] for j in (5,6,11,12)]
        for box,kpts in zip(boxes,points,strict=True):
            center=((box[:2]+box[2:])/2+origin).tolist()
            torso=kpts[ix].copy();torso[:,:2]+=origin
            store.append([center,torso.tolist()])
    pending.clear()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    os.environ['YOLO_OFFLINE']='true';os.environ['YOLO_CONFIG_DIR']=str(a.out/'config')
    torch.set_num_threads(3);cv2.setNumThreads(2)
    from ultralytics import YOLO
    import ultralytics
    protocol=(P/'protocol.json').read_bytes();pr=json.loads(protocol.decode('utf-8-sig'));cfg=pr['settings']
    if (a.out/'protocol.json').resolve()!=(P/'protocol.json').resolve():
        (a.out/'protocol.json').write_bytes(protocol)
    assert sha(a.weights.read_bytes())==pr['weight_sha256']
    net=YOLO(str(a.weights));assert net.task=='pose' and net.model.model[-1].kpt_shape==[18,3]
    v=a.data/'valid';images=sorted((v/'images').glob('*.jpg'));labels={f.stem:f for f in (v/'labels').glob('*.txt')}
    assert set(labels)=={i.stem for i in images} and len(images)==472
    whole=[];crops=[];records=[]
    for path in images:
        rgb=path.read_bytes();txt=labels[path.stem].read_bytes()
        img=cv2.imdecode(np.frombuffer(rgb,np.uint8),cv2.IMREAD_COLOR);height,width=img.shape[:2]
        rec=dict(id=path.stem.rsplit('_',1)[-1],image_sha256=sha(rgb),label_sha256=sha(txt),width=width,height=height,whole=[],regions=[])
        records.append(rec)
        for idx,line in enumerate(txt.decode('utf-8-sig').splitlines(),1):
            if not line.strip():continue
            cat,cx,cy,w,h=map(float,line.split());assert cat==0 and min(w,h)>0 and all(math.isfinite(n) for n in [cx,cy,w,h])
            lo=np.maximum([0,0],[(cx-w/2)*width,(cy-h/2)*height]);hi=np.minimum([width,height],[(cx+w/2)*width,(cy+h/2)*height])
            assert np.all(hi>lo)
            pad=cfg['crop_padding']*max(hi-lo);start=np.maximum(0,np.floor(lo-pad)).astype(int);end=np.minimum([width,height],np.ceil(hi+pad)).astype(int)
            reg=dict(row=idx,box=[*lo.tolist(),*hi.tolist()],crop=[]);rec['regions'].append(reg)
            crops.append((img[start[1]:end[1],start[0]:end[0]].copy(),start,reg['crop']))
            if len(crops)==cfg['batch']:infer(net,crops,cfg)
        if rec['regions']:
            whole.append((img,np.zeros(2),rec['whole']))
            if len(whole)==cfg['batch']:infer(net,whole,cfg)
    if whole:infer(net,whole,cfg)
    if crops:infer(net,crops,cfg)
    assert len({r['id'] for r in records})==len(records)
    assert sum(len(r['regions']) for r in records)==489
    out=dict(protocol_sha256=sha(protocol),source_yaml_sha256=sha((a.data/'data.yaml').read_bytes()),classes=net.names,ultralytics=ultralytics.__version__,torch=str(torch.__version__),opencv=cv2.__version__,records=records)
    with gzip.open(a.out/'detections.json.gz','wt',encoding='utf8') as f:json.dump(out,f,separators=(',',':'),allow_nan=False)
    print(len(records),'validation images,',sum(len(r['regions']) for r in records),'regions.')
if __name__=='__main__':main()
