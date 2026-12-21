"""从原始17关节骨架复查双人12关节齐全但未取得关联编号的位置。"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np

def trace(run, out):
    kit=run.resolve().parents[1]
    sys.path.insert(0,str(kit/'assets/core_validation_v1'))
    import prepare
    records=[]
    all_valid=0
    linked=0
    total=0
    saved_associate=prepare.assoc.associate
    ledger=[]
    def capture(*args):
        result=saved_associate(*args)
        ledger[:]=result[1]['ledger']
        return result
    prepare.assoc.associate=capture
    try:
        with ZipFile(kit/'raw/uav773.zip') as z,np.load(run/'work/evaluation.npz') as src:
            inputs,ids,indices=src['x'],src['sid'],src['time']
            for i,filename in enumerate(src['names']):
                x,sid,idx,_=prepare.parse(z.read(str(filename)).decode())
                np.testing.assert_array_equal(inputs[i],x)
                np.testing.assert_array_equal(ids[i],sid)
                np.testing.assert_array_equal(indices[i],idx)
                complete=x[:,2].astype(bool).all((0,2))
                all_valid+=int(complete.sum())
                linked+=int(((sid>=0)&complete).sum())
                total+=len(sid)
                for j in np.flatnonzero(complete & (sid<0)):
                    raw_number=int(idx[j])
                    row=ledger[raw_number]
                    assert row['frame']==raw_number and row['reason']
                    records.append([str(filename),int(j+1),raw_number+1,row['reason']])
    finally:
        prepare.assoc.associate=saved_associate
    counts=dict(Counter(rec[3] for rec in records))
    summary={'规则':prepare.assoc.POLICY,'总位置数':total,'关节齐全':all_valid,'齐全且有编号':linked,
             '齐全但无编号':len(records),'涉及片段数':len(set(rec[0] for rec in records)),'首个触发条件':counts}
    assert (total,all_valid,linked,len(records),summary['涉及片段数'])==(6784,5231,4935,296,83)
    assert counts=={'motion_gate':257,'people_too_close':32,'ambiguous_assignment':7}
    featured=json.loads((run/'审稿修订补算.json').read_text(encoding='utf8'))['案例'][0]['原档']
    summary['图7拥抱片段']=[rec[1:] for rec in records if rec[0]==featured]
    assert summary['图7拥抱片段']==[[24,113,'motion_gate'],[29,137,'motion_gate']]
    out.mkdir(parents=True,exist_ok=True)
    with (out/'关联中断296处.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['原档','采样位置_从1起','原帧_从1起','首个触发条件'])
        writer.writerows(records)
    (out/'关联规则逐帧核查.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    print(json.dumps(trace(args.run,args.out or args.run),ensure_ascii=False))

