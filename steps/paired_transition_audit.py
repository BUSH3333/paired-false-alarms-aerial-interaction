"""按真实正常动作逐片段、逐种子比较基线335段版与扩展561段版。"""
from pathlib import Path
from collections import Counter
import csv, json

SEEDS = (17, 42, 2026)
TARGET = {'踢人', '推人'}
CLASSES = TARGET | {'拍背', '递物', '握手', '拥抱'}

def export_transitions(run):
    run=Path(run)
    with (run/'航拍212段逐段预测.csv').open(encoding='utf-8-sig',newline='') as f:
        src=list(csv.DictReader(f))
    assert len(src)==len({x['原档路径'] for x in src})==212
    events=[]
    for x in src:
        y=x['真实动作']
        assert y in CLASSES
        if y in TARGET: continue
        grp='低' if float(x['有效关联帧比例'])<.5 else '较高'
        assert grp==x['分层']
        for seed in SEEDS:
            a=x['基线335_种子'+str(seed)]; b=x['扩展561_种子'+str(seed)]
            assert a in CLASSES and b in CLASSES
            if (a in TARGET)==(b in TARGET):continue
            label='新增' if b in TARGET else '消除'
            eligible=(label=='新增' and grp=='低' and a==y) or (label=='消除' and grp=='较高' and b==y)
            events.append(dict(原档路径=x['原档路径'],主参与者=x['主参与者'],日期编码=x['拍摄日期编码'],种子=seed,分组=grp,真实动作=y,基线判断=a,扩展判断=b,提示变化=label,符合图7单侧条件=int(eligible)))
    fields=['原档路径','主参与者','日期编码','种子','分组','真实动作','基线判断','扩展判断','提示变化','符合图7单侧条件']
    with (run/'误报迁移_逐段逐种子.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(events)
    result={}
    for label in ('新增','消除'):
        rows=[u for u in events if u['提示变化']==label]
        byclip=Counter(u['原档路径'] for u in rows)
        result[label]=dict(次数=len(rows),不同片段数=len(byclip),主参与者数=len({u['主参与者'] for u in rows}),日期编码数=len({u['日期编码'] for u in rows}),逐片段次数=dict(sorted(byclip.items())),原版判错其他正常动作次数=sum(u['基线判断'] not in TARGET and u['基线判断']!=u['真实动作'] for u in rows),扩展版判对原动作次数=sum(u['扩展判断']==u['真实动作'] for u in rows),各组次数=dict(Counter(u['分组'] for u in rows)),各种子次数=dict(Counter(u['种子'] for u in rows)))
    pairs=[]
    for seed in SEEDS:
        eligible=[u for u in events if u['种子']==seed and u['符合图7单侧条件']]
        groups=[[u for u in eligible if u['提示变化']==label] for label in ('新增','消除')]
        if all(groups):
            pairs=[min(g,key=lambda u:u['原档路径']) for g in groups];break
    actual=json.loads((run/'审稿修订补算.json').read_text('utf-8-sig'))['案例']
    assert [(u['原档路径'],u['种子']) for u in pairs]==[(u['原档'],u['种子']) for u in actual]
    result['图7选例']=[{f:u[f] for f in ('原档路径','种子','提示变化','真实动作','基线判断','扩展判断')} for u in pairs]
    (run/'误报迁移_核对.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True,type=Path)
    export_transitions(p.parse_args().run)

