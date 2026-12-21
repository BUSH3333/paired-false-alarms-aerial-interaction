"""Recount frozen single-image observations without requiring the source photos."""
from pathlib import Path
import argparse,csv,gzip,hashlib,json,math,os
from collections import Counter

def count_candidates(detections,bounds,threshold):
    total=qualified=0
    for (x,y),joints in detections:
        if not (bounds[0]<=x<bounds[2] and bounds[1]<=y<bounds[3]):continue
        total+=1
        # Stored order: left shoulder, right shoulder, left hip, right hip.
        for shoulder,hip in ((joints[0],joints[2]),(joints[1],joints[3])):
            if min(shoulder[2],hip[2])>=threshold and math.dist(shoulder[:2],hip[:2])>0:
                qualified+=1
                break
    return total,qualified

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[1]/'assets/still_review');parser.add_argument('--out',type=Path)
    args=parser.parse_args();source=args.source;out=args.out or Path(os.environ['PAPER_RUN_DIR'])/'单帧输入核查';out.mkdir(exist_ok=True,parents=True)
    with gzip.open(source/'detections.json.gz','rt',encoding='utf8') as f:archive=json.load(f)
    protocol=(source/'protocol.json').read_bytes()
    assert hashlib.sha256(protocol).hexdigest()==archive['protocol_sha256']
    settings=json.loads(protocol.decode('utf-8-sig'))['settings']
    rows=[];records=archive['records'];image_transitions=Counter()
    assert len({r['id'] for r in records})==len(records)
    for rec in records:
        image_flags=[False,False]
        for reg in rec['regions']:
            raw,whole=count_candidates(rec['whole'],reg['box'],settings['joint_conf'])
            clipped,crop=count_candidates(reg['crop'],reg['box'],settings['joint_conf'])
            image_flags[0]|=whole>=2;image_flags[1]|=crop>=2
            rows.append((rec['id'],reg['row'],raw,whole,clipped,crop))
        if rec['regions']:image_transitions[tuple(image_flags)]+=1
    total=len(rows)
    table=[]
    for name,idx in [('整图',3),('标注框裁剪',5)]:
        n=[r[idx] for r in rows];bins=[n.count(0),n.count(1),sum(v>=2 for v in n)]
        table.append([name,*bins,f'{100*bins[2]/total:.2f}'])
    transitions=Counter((r[3]>=2,r[5]>=2) for r in rows)
    def trans(c):
        return dict(both=c[True,True],crop_only=c[False,True],whole_only=c[True,False],neither=c[False,False])
    result=dict(images=len(records),nonempty=sum(bool(r['regions']) for r in records),empty=sum(not r['regions'] for r in records),regions=total,
                image_transitions=trans(image_transitions),region_transitions=trans(transitions),table=table,
                region_raw_two=[sum(r[i]>=2 for r in rows) for i in (2,4)])
    assert all(sum(row[1:4])==total for row in table)
    reference=source/'counts.json'
    if reference.exists() and json.loads(reference.read_text(encoding='utf8'))!=result:raise ValueError('数据与归档计数不一致')
    with (out/'逐区域核查.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['图像编号','标注行号','整图候选数','整图肩髋达标候选数','裁剪候选数','裁剪肩髋达标候选数']);w.writerows(rows)
    (out/'counts.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
