"""Recompute the common-action table and external per-video counts."""
import csv,json,os,subprocess,sys
from pathlib import Path
import numpy as np
KIT=Path(__file__).resolve().parents[1]
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load_json(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def groups(rows):
    for group in ('低','较高'):
        group_rows=[r for r in rows if (r['q']<.5)==(group=='低')]
        usable=[r for r in group_rows if r['valid']]
        flags=[sum(int(y in (0,1)) for y in r['pred']) for r in usable]
        yield [group,len(group_rows),len(usable),sum(flags),3*len(usable),sum(x>0 for x in flags)]
def main():
    out=Path(os.environ['PAPER_RUN_DIR']);assets=KIT/'assets';source=assets/'okutama_review'
    target=out/'Okutama';subprocess.run([sys.executable,str(source/'score_ok.py'),'--out',str(target)],check=True)
    ok=read(target/'scores.csv')
    if ok!=read(source/'scores.csv'):raise ValueError('Frozen Okutama replay differs from the archived scores.')
    sets={}
    with np.load(out/'work/fresh_evaluation.npz') as data:
        pred=data['561_old_part_time'].argmax(-1)
        sets['UAV-Human']=[dict(q=data['q'][i],valid=data['valid'][i],pred=pred[:,i]) for i,y in enumerate(data['y']) if y in (3,5)]
    excluded=load_json(assets/'aeriform_review/review_decision.json')['exclude_video']
    ext=[r for r in read(assets/'aeriform_review/predictions.csv') if r['video']!=excluded]
    for name,rows,prefix in [('Aeriform',ext,'561_old_part_time_'),('Okutama',ok,'')]:
        sets[name]=[dict(q=float(r['q']),valid=r['valid']=='True',pred=[int(r[prefix+s]) for s in ('17','42','2026')],video=r['video']) for r in rows]
    table=[[name,g,n,v,f'{fp}/{den}' if den else '—',ever if den else '—'] for name,rows in sets.items() for g,n,v,fp,den,ever in groups(rows)]
    videos={v:list(groups([r for r in sets['Okutama'] if r['video']==v])) for v in ('1.1.8','1.1.9','1.2.1','1.2.3','1.2.10')}
    sys.path.insert(0,str(source))
    from trace_ok import trace
    upstream=trace(source,source/'poses.npz')
    if upstream!=load_json(source/'trace.json'):raise ValueError('Upstream coverage audit differs from archived trace.')
    result={'Okutama姿态检查':upstream,'表3':table,'Okutama分视频':videos}
    (out/'同动作跨库复核.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print(table)
if __name__=='__main__':main()
