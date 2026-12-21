"""复算综合精修稿第4.2、4.6节的补充统计。依赖论文复现包中的 NumPy。
在包目录运行 python 补算精修稿分层统计.py，或在命令末尾指定某个运行结果目录。
"""
import argparse
import json
from pathlib import Path

import numpy as np


def latest_complete(package):
    runs = sorted((package / "运行结果").glob("*/run.json"), reverse=True)
    for manifest in runs:
        status = json.loads(manifest.read_text(encoding="utf-8-sig")).get("status")
        if status == "complete" and (manifest.parent / "work/fresh_evaluation.npz").is_file():
            return manifest.parent
    raise FileNotFoundError("请先完成一次复测，或在命令末尾指定已完成的运行结果目录。")


def contrast(changes, selected, low):
    """各随机种子的组间变化差，单位为百分点。"""
    if not (selected & low).any() or not (selected & ~low).any():
        raise ValueError("至少一组没有正常片段，无法计算组间差。")
    return 100 * (changes[:, selected & low].mean(axis=1)
                  - changes[:, selected & ~low].mean(axis=1))


def check(run):
    with np.load(run / "work/fresh_evaluation.npz", allow_pickle=False) as archive:
        truth = archive["y"]
        people = archive["person"]
        low = archive["q"] < 0.5
        if not archive["valid"].all():
            raise ValueError("本程序适用于论文中全量可分类的航拍评价集。")
        baseline = archive["335_old"].argmax(axis=-1) < 2
        matched = archive["561_old"].argmax(axis=-1) < 2
        extended = archive["561_old_part_time"].argmax(axis=-1) < 2
        ensemble = archive["561_pool"].argmax(axis=-1).squeeze(axis=0)

    normal = truth >= 2
    participants = np.unique(people)
    changes = extended.astype(int) - baseline.astype(int)
    same_size = extended.astype(int) - matched.astype(int)
    print("数据目录", run)
    print("种子顺序为17、42、2026，以下变化差的单位为百分点。")
    for group_name, mask in (("低比例组", normal & low), ("较高比例组", normal & ~low)):
        print(group_name, "正常片段", int(mask.sum()))
        for model, name in ((baseline, "基线335"), (extended, "扩展561")):
            flags = model[:, mask]
            print(name, "误报次数", int(flags.sum()), "涉及片段", int(flags.any(axis=0).sum()))
        for name, flags in (("新增", extended & ~baseline), ("消除", baseline & ~extended)):
            distinct = flags.any(axis=0) & mask
            print(name, "次数", int(flags[:, mask].sum()), "片段", int(distinct.sum()),
                  "主参与者", len(np.unique(people[distinct])),
                  "拍背、拥抱、递物、握手段数", [int((distinct & (truth == k)).sum()) for k in range(2, 6)])
    for name, delta in (("主对照", changes), ("561段同规模", same_size)):
        per_seed = contrast(delta, normal, low)
        print(name, "各种子", np.round(per_seed, 2), "均值", round(per_seed.mean(), 2))
    leave_one = [contrast(changes, normal & (people != p), low).mean() for p in participants]
    class_equal = [contrast(changes, truth == k, low).mean() for k in range(2, 6)]
    print("逐人剔除范围", np.round([min(leave_one), max(leave_one)], 2))
    print("四类正常动作等权", round(float(np.mean(class_equal)), 2))

    false_alarm = (ensemble < 2) & normal
    print("集成六类判对", int((ensemble == truth).sum()), "/", len(truth))
    print("集成踢推检出", int(((ensemble < 2) & ~normal).sum()), "/", int((~normal).sum()))
    for name, group in (("全部", normal), ("低比例组", normal & low), ("较高比例组", normal & ~low)):
        print("集成误报", name, int((false_alarm & group).sum()), "/", int(group.sum()))
    n = len(participants)
    weights = np.random.default_rng(20261130).multinomial(n, np.full(n, 1 / n), 10000)
    errors = np.array([false_alarm[people == p].sum() for p in participants])
    counts = np.array([normal[people == p].sum() for p in participants])
    denominators = weights @ counts
    usable = denominators > 0
    rates = 100 * (weights @ errors)[usable] / denominators[usable]
    print("固定集成正常误报率的95%描述性区间（%）", np.round(np.percentile(rates, [2.5, 97.5]), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, help="已完成的运行结果目录，默认选用包内最近一次。")
    arguments = parser.parse_args()
    check(arguments.run if arguments.run is not None else latest_complete(Path(__file__).resolve().parent))
