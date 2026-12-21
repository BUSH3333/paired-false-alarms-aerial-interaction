"""Recalculate review strata and Figure 6 using the current run's frozen predictions."""
import csv
import json
import os
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parents[1]
ACTIONS = {2: '拍背', 3: '拥抱', 4: '递物', 5: '握手'}


def save_csv(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def counts(mask, flags):
    selected = flags[:, mask]
    return {'片段': int(mask.sum()), '误报': int(selected.sum()),
            '判断': selected.size, '曾误报': int(selected.any(axis=0).sum())}


def rate(cell):
    return 100 * cell['误报'] / cell['判断']


def strata(q, y, flags):
    return [counts((y >= 2) & group, flags) for group in (q < .5, q >= .5)]


def budget_range(values, errors, budget):
    cutoff = np.sort(values)[budget - 1]
    below, tied = values < cutoff, values == cutoff
    remaining = budget - int(below.sum())
    fixed = int(errors[below].sum())
    pool = np.sort(errors[tied])
    return fixed + int(pool[:remaining].sum()), fixed + int(pool[-remaining:].sum())


def external():
    source = KIT / 'assets/aeriform_review'
    exclude = json.loads((source / 'review_decision.json').read_text(encoding='utf-8'))['exclude_video']
    with (source / 'predictions.csv').open(encoding='utf-8-sig') as file:
        rows = [r for r in csv.DictReader(file) if r['video'] != exclude]
    judged = [r for r in rows if r['valid'] == 'True']
    alarms = set()
    table = []
    for action, code in [('handshaking',5),('hugging',3),('全部',None)]:
        group = [r for r in rows if code is None or r['label'] == action]
        usable = [r for r in group if r['valid'] == 'True']
        correct = false = ever = 0
        for r in usable:
            preds = [int(r['561_old_part_time_' + s]) for s in ('17','42','2026')]
            target = {'handshaking':5, 'hugging':3}[r['label']]
            hits = sum(p in (0,1) for p in preds)
            correct += preds.count(target)
            false += hits
            ever += bool(hits)
            if hits:
                alarms.add(r['video'])
        table.append([len(group), len(usable), correct, false, ever])
    q = np.array([float(r['q']) for r in rows])
    split = json.loads((source / 'protocol.json').read_text(encoding='utf-8'))['q']
    return {'低比例片段': int((q < split).sum()), '较高比例片段': int((q >= split).sum()),
            '最高关联比例': float(q.max()), '附表C':table, '纳入视频':len({r['video'] for r in rows}),
            '可分类视频':len({r['video'] for r in judged}), '曾误报视频':len(alarms)}


def main():
    out = Path(os.environ['PAPER_RUN_DIR'])
    work = out / 'work'
    manifest = json.loads((KIT / 'assets/core_validation_v1/manifest.json').read_text(encoding='utf-8'))
    rows = [r for r in manifest if r['split'] == 'evaluation']
    days = np.array([r['day'] for r in rows])
    with np.load(work / 'fresh_evaluation.npz') as batch:
        q, y, names = batch['q'], batch['y'], batch['names']
        assert batch['valid'].all()
        base = batch['335_old'].argmax(-1) < 2
        extended = batch['561_old_part_time'].argmax(-1) < 2
        pool = batch['561_pool'].argmax(-1) < 2
    np.testing.assert_array_equal(names,[r['name'] for r in rows])
    with np.load(work / 'linked_fraction.npz') as linked:
        np.testing.assert_array_equal(linked['names'], names)
        strict = linked['q']
    with np.load(work / 'evaluation.npz') as inputs:
        np.testing.assert_array_equal(inputs['names'], names)
        mask = inputs['x'][:,:,2]
        visible = mask.mean(axis=(1,2,3))
        complete = mask.astype(bool).all(axis=(1,3))
        sid = inputs['sid']
        np.testing.assert_array_equal(q, (sid >= 0).mean(axis=1))
        unlinked = complete & (sid < 0)
        fully_visible = {'位置数': int(complete.sum()), '无关联编号位置数': int(unlinked.sum()),
                         '涉及片段数': int(unlinked.any(axis=1).sum())}
    normal = y >= 2
    by_action = {}
    for code, action in ACTIONS.items():
        by_action[action] = [counts((y == code) & group, extended) for group in (q < .5, q >= .5)]
    rates = [[rate(c) for c in group] for group in by_action.values()]
    errors = extended.sum(axis=0) * normal
    budgets = []
    for budget in (21,42,52,63):
        budgets.append([budget, *budget_range(q,errors,budget), *budget_range(visible,errors,budget)])
    save_csv(out/'图6_回查.csv',['回查段数','关联最少','关联最多','可见最少','可见最多'],budgets)
    dates = []
    for day in ['全量', *sorted(set(days))]:
        keep = days != day
        ext_low,ext_high = strata(q[keep], y[keep], extended[:,keep])
        base_low,base_high = strata(q[keep], y[keep], base[:,keep])
        gap = rate(ext_low) - rate(ext_high)
        dates.append([day, gap, gap - (rate(base_low) - rate(base_high))])
    save_csv(out/'图6_日期.csv',['剔除日期','扩展版组间差_百分点','两版变化之差_百分点'],dates)
    from review_figure import draw
    draw(out/'图6_等量回查与日期敏感性.png',budgets,dates)
    changed = (q < .5) != (strict < .5)
    result = {'含起始帧':strata(q,y,extended), '仅连续匹配':strata(strict,y,extended),
              '双人所选关节全部有效':fully_visible, '换组片段':int(changed.sum()),'换组正常片段':int((changed & normal).sum()),
              '按动作':by_action,'等权误报率百分数':np.mean(rates,axis=0).tolist(),
              '集成分组':strata(q,y,pool),'Aeriform':external()}
    (out/'分层复核.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('已复算两种关联口径、四类动作、集成误报、图6及Aeriform归档判断。')


if __name__ == '__main__':
    main()

