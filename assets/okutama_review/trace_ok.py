"""Count stages before temporal sampling using saved keypoints and source boxes."""
from pathlib import Path
import csv,sys,json
import numpy as np
from cohort_ok import P,read_tracks
def trace(source,poses):
    clips=json.loads((source/'clips.json').read_text(encoding='utf8'))
    raw=source/'raw/TestSetFrames';height=[];rows=[]
    with np.load(poses) as archive:
        for key in sorted(archive.files,key=int):
            c=clips[int(key)];pos=archive[key];present=(pos!=0).any(axis=(2,3))
            frames=read_tracks(raw,c['video']);hh=[]
            for t in range(c['a'],c['b']+1):
                for i in (c['i'],c['j']):
                    box=frames[t][i][1];hh.append(box[3]-box[1])
            height.extend(hh)
            rows.append([int(key),c['video'],len(pos),int(present.any(axis=1).sum()),int(present.all(axis=1).sum()),float(np.median(hh))])
    return {'分段':rows,'片段帧合计':sum(r[2] for r in rows),'有单人或双人点的片段':sum(r[3]>0 for r in rows),'有同帧双人点的片段':sum(r[4]>0 for r in rows),'有单人或双人点的片段帧':sum(r[3] for r in rows),'有同帧双人点的片段帧':sum(r[4] for r in rows),'框高中位数像素':float(np.median(height)),'框高四分位数像素':list(np.percentile(height,[25,75]))}
if __name__=='__main__':
    out=trace(P,Path(sys.argv[1]));print(json.dumps(out,ensure_ascii=False));Path(sys.argv[2]).write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf8')
