"""Extract eligible pairs from Okutama-Action's original TestSetFrames directory."""
from pathlib import Path
from collections import defaultdict
import json, math, sys
P=Path(__file__).parent
RECORDINGS=('1.1.8','1.1.9','1.2.1','1.2.3','1.2.10')
ACTIONS={'Hand Shaking':'handshaking','Hugging':'hugging'}
def read_tracks(raw,video):
    src=raw/'Labels'/'SingleActionTrackingLabels'/'3840x2160'/(video+'.txt')
    frames=defaultdict(dict)
    for line in src.read_text(encoding='utf-8-sig').splitlines():
        meta,*labels=line.split('"')
        track,x1,y1,x2,y2,t,lost,occ,generated=map(int,meta.split())
        if lost or min(x2-x1,y2-y1)<=0 or len(labels)<3 or labels[2] not in ACTIONS:continue
        entry=(ACTIONS[labels[2]],(x1/3,y1/3,x2/3,y2/3))
        if track in frames[t] and frames[t][track]!=entry:raise ValueError((video,t,track))
        frames[t][track]=entry
    return frames
def eligible(frames):
    runs=defaultdict(list)
    for t,people in sorted(frames.items()):
        closest={}
        for i,(label,(x,y,X,Y)) in people.items():
            ranked=sorted((math.hypot(x+X-u-U,y+Y-v-V)/2,j,max(Y-y,V-v)) for j,(other,(u,v,U,V)) in people.items() if j!=i and other==label)
            if ranked and ranked[0][0]<=1.5*ranked[0][2] and (len(ranked)==1 or ranked[0][0]<ranked[1][0]):closest[i]=ranked[0][1]
        for i,j in closest.items():
            if i<j and closest.get(j)==i:
                seq=runs[people[i][0],i,j]
                if seq and seq[-1][1]+1==t:seq[-1][1]=t
                else:seq.append([t,t])
    for (label,i,j),spans in sorted(runs.items()):
        groups=[]
        for a,b in spans:
            if groups and a-groups[-1][-1][1]<=30:groups[-1].append((a,b))
            else:groups.append([(a,b)])
        for group in groups:
            a,b=max(group,key=lambda p:p[1]-p[0])
            if b-a+1>=15:yield dict(label=label,i=i,j=j,a=a,b=b)
def image_path(raw,video,t):
    time={'1':'Morning','2':'Noon'}[video.split('.')[1]]
    return raw/'Drone1'/time/'Extracted-Frames-1280x720'/video/(str(t)+'.jpg')
if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else P/'raw/TestSetFrames'
    clips=[dict(video=v,**c) for v in RECORDINGS for c in eligible(read_tracks(root,v))]
    (P/'clips.json').write_text(json.dumps(clips,indent=2),encoding='utf8')
    print('clips',len(clips),'frames',sum(c['b']-c['a']+1 for c in clips));print(clips)
