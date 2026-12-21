"""按原片段与匹配种子复核两种计数，并核对同规模对照。"""
from pathlib import Path
import argparse
from collections import Counter
import json
import csv
import numpy as np

SEEDS = (17, 42, 2026)
LABELS = ('踢人', '推人', '拍背', '拥抱', '递物', '握手')
def paired_counts(baseline, updated):
    return dict(均无=int((~baseline & ~updated).sum()),
                均有=int((baseline & updated).sum()),
                仅基线=int((baseline & ~updated).sum()),
                仅扩展=int((~baseline & updated).sum()))

def audit(run, output):
    with np.load(run/'work/fresh_evaluation.npz') as batch:
        names=batch['names'].astype(str)
        actual=batch['y']
        use=actual>=2
        low=use & (batch['q']<.5)
        high=use & ~low
        at={key:batch[key].argmax(-1) for key in ('335_old','561_old','561_old_part_time')}
        pool=batch['561_pool'][0].argmax(-1)
    assert len(names)==len(set(names))==212 and (int(low.sum()),int(high.sum()))==(35,105)
    ext=at['561_old_part_time']<2
    base=at['335_old']<2
    detail=[]
    for name,mask in [('低',low),('较高',high)]:
        for idx in np.flatnonzero(mask):
            x=base[:,idx]
            y=ext[:,idx]
            detail.append([names[idx],LABELS[actual[idx]],name,*map(int,x),*map(int,y),int(x.sum()),int(y.sum()),
                           int((~x&y).sum()),int((x&~y).sum()),
                           ('均未误报','仅扩展版','仅基线版','两版均有')[int(x.any())*2+int(y.any())],LABELS[pool[idx]]])
    info={}
    for arm,tag in [('335_old','主比较'),('561_old','同为561段拟合')]:
        left=at[arm]<2
        table={}
        deltas=[]
        for group,mask in [('全部',use),('低比例',low),('较高比例',high)]:
            x=left[:,mask]
            y=ext[:,mask]
            d=(y.sum(axis=1)-x.sum(axis=1))/mask.sum()*100
            table[group]={'片段数':int(mask.sum()),'配对判断':paired_counts(x,y),
                          '片段内至少一次':paired_counts(x.any(0),y.any(0)),
                          '种子顺序':list(SEEDS),'基线次数':x.sum(1).tolist(),'扩展次数':y.sum(1).tolist(),
                          '同一片段既新增又消除':int(((~x&y).any(0)&(x&~y).any(0)).sum())}
            if group!='全部':deltas.append(d)
        differences=deltas[0]-deltas[1]
        table['逐种子组间变化差_百分点']=differences.tolist()
        table['三种子平均_百分点']=float(differences.mean())
        info[tag]=table
    info['集成误报段数']=int((pool[use]<2).sum())
    report=info['主比较']['全部']
    assert report['配对判断']==dict(均无=389,均有=19,仅基线=6,仅扩展=6)
    assert report['片段内至少一次']==dict(均无=117,均有=16,仅基线=3,仅扩展=4)
    assert report['同一片段既新增又消除']==0
    assert sum(v[11]>0 and v[9]>0 for v in detail)==2
    assert sum(v[12]>0 and v[10]>0 for v in detail)==1
    if (run/'航拍212段逐段预测.csv').is_file():
        with (run/'航拍212段逐段预测.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        assert [u['原档路径'] for u in rows]==names.tolist()
        for idx,u in enumerate(rows):
            for key,prefix in [('335_old','基线335'),('561_old_part_time','扩展561')]:
                assert [u[f'{prefix}_种子{seed}'] for seed in SEEDS]==[LABELS[v] for v in at[key][:,idx]]
    output.mkdir(parents=True,exist_ok=True)
    (output/'误报两种口径.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
    with (output/'正常互动140段_三种子配对.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['原档','真实动作','组别',*[f'{model}误报_{seed}' for model in ('基线','扩展') for seed in SEEDS],
                         '基线误报次数','扩展误报次数','配对新增次数','配对消除次数','按段曾误报','概率集成结果'])
        writer.writerows(detail)
    return info
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.run,args.out or args.run),ensure_ascii=False))

