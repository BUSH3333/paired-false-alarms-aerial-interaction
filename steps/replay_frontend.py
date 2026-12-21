"""Replay alternative skeletons with the same frozen classifier and compare shared visibility."""
import argparse,csv,json,os,subprocess,sys
from pathlib import Path
import numpy as np

ARMS=[('原19段','逐人姿态','old_rtm'),('新增样本','原流程','new_original'),('新增样本','逐人姿态','new_rtm')]
def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def cell(rows,low):
    group=[r for r in rows if (float(r['q'])<.5)==low]
    usable=[r for r in group if r['valid']=='True']
    false=[sum(int(r[s]) in (0,1) for s in ('17','42','2026')) for r in usable]
    return [len(group),len(usable),sum(false),3*len(usable),sum(n>0 for n in false)]
def overview(group,arm,rows):
    lo,hi=cell(rows,True),cell(rows,False)
    pair=lambda a:f'{a[2]}/{a[3]}' if a[3] else '—'
    return [group,arm,f'{lo[1]+hi[1]}/{len(rows)}',f'{lo[0]}/{hi[0]}',pair(lo),pair(hi)]
def visibility(work):
    with np.load(work/'evaluation.npz') as x,np.load(work/'fresh_evaluation.npz') as f:
        np.testing.assert_array_equal(x['names'],f['names'])
        mask=x['x'][:,:,2];assert set(np.unique(mask))<={0,1}
        v=mask.sum((1,2,3)).astype(int);y=f['y'];q=f['q']
        assert mask[0].size==768
        bins=[(y>=2)&(q<.5),(y>=2)&(q>=.5)]
        shared=set(v[bins[0]])&set(v[bins[1]])
        return dict(ranges=[[int(v[t].min()),int(v[t].max())] for t in bins],overlap=[dict(count=int(a),low=int((bins[0]&(v==a)).sum()),high=int((bins[1]&(v==a)).sum())) for a in sorted(shared)],within_action_levels={str(a):[int(n) for n in sorted(set(v[(y==a)&bins[0]])&set(v[(y==a)&bins[1]]))] for a in [2,3,4,5]})
def main():
    p=argparse.ArgumentParser();base=Path(__file__).resolve().parents[1]/'assets';p.add_argument('--assets',type=Path,default=base)
    p.add_argument('--source',type=Path,default=None);p.add_argument('--runner',type=Path,default=None);p.add_argument('--out',type=Path,default=None);p.add_argument('--work',type=Path,default=None)
    args=p.parse_args();out=args.out or Path(os.environ['PAPER_RUN_DIR'])/'前端对照';out.mkdir(parents=True,exist_ok=True)
    src=args.source or args.assets/'frontend_check';ok=args.assets/'okutama_review';runner=args.runner or ok/'score_ok.py'
    work=args.work or out.parent/'work';vis=visibility(work)
    original=read_csv(ok/'scores.csv')
    table=[overview('原19段','原流程',original)];detail={}
    counts={}
    for group,arm,code in ARMS:
        dest=out/code
        subprocess.run([sys.executable,str(runner),'--assets',str(args.assets),'--cohort-dir',str(ok if code=='old_rtm' else src),'--poses',str(src/(code+'.npz')),'--out',str(dest)],check=True)
        rows=read_csv(dest/'scores.csv')
        table.append(overview(group,arm,rows))
        counts[code]=[cell(rows,True),cell(rows,False)]
        detail[code]={'by_video':{v:[cell([r for r in rows if r['video']==v],True),cell([r for r in rows if r['video']==v],False)] for v in sorted({r['video'] for r in rows})},'by_action':{a:[cell([r for r in rows if r['label']==a],True),cell([r for r in rows if r['label']==a],False)] for a in ('handshaking','hugging')}}
    result={'表4':table,'按组':[ '纳入段数','可分类段数','误报判断','可分类判断','曾误报段数'],'组别顺序':['低','较高'],'counts':counts,'detail':detail,'可见数重叠':vis}
    ref=src/'counts.json'
    if ref.exists() and json.loads(ref.read_text(encoding='utf8'))!=result:raise ValueError('归档结果与本次重放不一致')
    (out/'counts.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(table,vis)
if __name__=='__main__':main()
