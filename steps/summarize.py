"""Export human-readable, clip-level checks from this run's numerical outputs."""
import csv
import json
import os
from pathlib import Path
import platform
import sys
import numpy as np
import torch

out = Path(os.environ["PAPER_RUN_DIR"])
kit = Path(__file__).resolve().parents[1]
def read(name):
    return json.loads((out/name).read_text(encoding="utf-8"))
audit = read("manuscript_audit.json")
inf = read("inference_checks.json")
raw = read("raw_checks.json")
budget = read("budget_check.json")
strata = audit["strata"]["335_old_0.5"]
with (out/"表2_误报与检出.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f)
    w.writerow(["分层与计数","分母/段","种子17","种子42","种子2026","至少一次","配对新增次数","配对消除次数"])
    for key,label in [("low_FP","低比例组误报"),("high_FP","较高比例组误报"),("low_TP","低比例组检出"),("high_TP","较高比例组检出")]:
        row=strata[key]
        pairs=[*zip(row["a"],row["b"]),row["distinct"]]
        w.writerow([label,row["n"],*[f"{a} → {b}" for a,b in pairs],row["new"],row["gone"]])

manifest=json.loads((kit/"assets/core_validation_v1/manifest.json").read_text(encoding="utf-8"))
test=[r for r in manifest if r["split"]=="evaluation"]
dev_days={r["day"] for r in manifest if r["split"]!="evaluation"}
with np.load(out/"work/fresh_evaluation.npz") as batch:
    np.testing.assert_array_equal(batch["names"], [r["name"] for r in test])
    same=np.array([r["day"] in dev_days for r in test])
    y,q=batch["y"],batch["q"]
    ensemble=batch["561_pool"][0].argmax(-1)
    ext=batch["561_old_part_time"].argmax(-1)
    geom=batch["561_old_part_time_only"].argmax(-1)
    dates={}
    for label,mask in [("重合日期",same),("其他日期",~same)]:
        group={"片段数":int(mask.sum()),"日期数":len({r["day"] for r,b in zip(test,mask) if b}),
               "集成判对":int(((ensemble==y)&mask).sum())}
        for name,take in [("低比例",q<.5),("较高比例",q>=.5)]:
            use=mask & take & (y>=2)
            group[name]={"正常片段":int(use.sum()),"扩展逐种子误报合计":int((ext[:,use]<2).sum()),
                         "集成误报":int((ensemble[use]<2).sum())}
        dates[label]=group
    error_counts={}
    for label,pred in [("融合",ext),("几何",geom)]:
        error_counts[label]={"FP":float((pred[:,y>=2]<2).sum(1).mean()),
                             "FN":float((pred[:,y<2]>=2).sum(1).mean())}
    fp_gain=error_counts["几何"]["FP"]-error_counts["融合"]["FP"]
    fn_cost=error_counts["融合"]["FN"]-error_counts["几何"]["FN"]
extra={"日期编码复核":dates,"错误代价":error_counts,"误报漏检代价平衡比":fp_gain/fn_cost,
       "环境":{"python":sys.version.split()[0],"numpy":np.__version__,"torch":str(torch.__version__),"os":platform.platform()}}
(out/"补充核对.json").write_text(json.dumps(extra,ensure_ascii=False,indent=2),encoding="utf-8")
metrics=inf["roles"]["evaluation"]["metrics"]
push=inf["roles"]["calibration"]["push_check"]
interaction=strata["FP_interaction"]
lo,hi=interaction["ci_points"]
pool=metrics["561_pool"]
review=read("分层复核.json")
visible_check=review["双人所选关节全部有效"]
aeriform=review["Aeriform"]
lines=[
    "航拍双人交互识别论文 · 数据复测",
    "核对稿件  "+Path(audit["source"]).name,
    "稿件 SHA-256  "+audit["source_document_sha256"],
    "模式  "+("完整复测" if os.environ["PAPER_MODE"]=="full" else "快速复测（跳过重新训练和拟合）"),
    "",
    "原始数据与论文表格",
    f"训练侧 {raw['splits']['fit']['n']} + {raw['splits']['selection']['n']} + {raw['splits']['calibration']['n']} 段，航拍评价 {raw['splits']['evaluation']['n']} 段，固定机位 NTU {raw['splits']['external_ntu']['n']} 段。",
    f"{'、'.join(audit['cells_checked'])} 共核对 {sum(audit['cells_checked'].values())} 个数据单元，差异 {len(audit['disagreements'])} 个。",
    "表2的三个种子按同一片段配对。箭头左侧为基线335段版，右侧为扩展561段版。",
    f"基线与扩展正常误报率分别为 {100*metrics['335_old']['fpr']:.2f}% 和 {100*metrics['561_old_part_time']['fpr']:.2f}%。",
    f"低比例组新增 {strata['low_FP']['new']} 次、消除 {strata['low_FP']['gone']} 次；较高比例组新增 {strata['high_FP']['new']} 次、消除 {strata['high_FP']['gone']} 次。",
    f"两组误报率变化之差 {interaction['points']:.2f} 个百分点（95%描述性区间 {lo:.2f} 至 {hi:.2f}）。",
    "",
    f"双人各12个关节均有效的位置 {visible_check['位置数']} 个，其中无关联编号 {visible_check['无关联编号位置数']} 个，涉及 {visible_check['涉及片段数']} 段。",
    f"Aeriform分界两侧分别有 {aeriform['低比例片段']}、{aeriform['较高比例片段']} 段，最高关联比例 {aeriform['最高关联比例']:.5f}。",
    "",
    "握手与拥抱（表3）：各库分别按原0.5分界，字段为库名、组别、纳入、可分类、误报判断/可分类判断及曾误报段数。",
    *["  ".join(str(x) for x in row) for row in read("同动作跨库复核.json")["表3"]],
    "",
    "Okutama相同片段、两种姿态流程（表4）：样本、流程、可分类/纳入、低/较高组段数、低组和较高组误报/可分类判断。",
    *["  ".join(str(x) for x in row) for row in read("前端对照/counts.json")["表4"]],
    "共同可见数：" + str(read("前端对照/counts.json")["可见数重叠"]),
    "",
    "新增四类正常动作低组、较高组（纳入、可分类、误报数、可分类判断数、曾误报段数）：" + str(read("新增正常动作/normal_counts.json")["overall"]),
    "候选配置与推人漏检",
    f"{len(metrics)} 个配置中有 {len(inf['within_budget'])} 个满足原基线误报上限25/420，在本批212段上按准确率排序，达标配置中排名第一的是 {inf['within_budget'][0]}。",
    f"561段三种子集成判对 {budget['ensemble_correct']}/212 段，准确率 {100*pool['accuracy']:.2f}%，宏F1 {100*pool['macro_f1']:.2f}%，正常互动误报 {budget['ensemble_fp']}/140。",
    f"112段复核组中 {push['missed_push']} 段推人漏检，复判找回 {push['recovered']} 段。同候选排序AUC为 {push['rank_wins'][0]/push['pairs']:.3f} 和 {push['rank_wins'][1]/push['pairs']:.3f}。",
    f"集成按日期复核，重合日期判对 {dates['重合日期']['集成判对']}/{dates['重合日期']['片段数']} 段，其他日期判对 {dates['其他日期']['集成判对']}/{dates['其他日期']['片段数']} 段。",
    "上述比较使用历史评价片段。独立航拍盲测仍需另有符合条件的录像。",
]
lines.extend(["", "图6的并列截点及23个日期的结果分别见图6_回查.csv和图6_日期.csv。", "分层复核.json记录两种起始帧口径、四动作等权、集成分组及外部逐视频计数。"])
if "附表H" in audit["cells_checked"]:
    still=read("单帧输入核查/counts.json")
    paired=still["region_transitions"]
    lines.append(f"附表H共 {still['regions']} 个标注区域。两种输入都留下至少两个肩髋达标候选的有 {paired['both']} 个，只在裁剪时达到的有 {paired['crop_only']} 个，只在整图时达到的有 {paired['whole_only']} 个。逐区域结果在“单帧输入核查/逐区域核查.csv”。")
if Path(audit["source"]).name.endswith(("_评审清单修订稿.docx","_问题复核修订稿.docx","_余项修订稿.docx","_逐段配对修订稿.docx","_图表与方法修订稿.docx")):
    for role,title in [("evaluation","UAV-Human"),("external_ntu","NTU RGB+D")]:
        with np.load(out/"work"/f"fresh_{role}.npz") as archive:
            valid=archive["valid"]; y=archive["y"]
            positive=int(np.sum(valid & (y<2))); negative=int(np.sum(valid & (y>=2)))
            lines.append(f"{title}准确率分母为{len(y)}段。AUC仅对有有效关节掩码的{int(valid.sum())}段计分，含踢推{positive}段、正常互动{negative}段，正负配对数为{positive*negative}。")
    new_actions=read("新增正常动作/normal_counts.json")["by_action"]
    old_counts={}
    with (out/"航拍212段逐段预测.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            action=row["真实动作"]
            if action in ("踢人","推人"):
                continue
            group=int(float(row["有效关联帧比例"])>=0.5)
            count=old_counts.setdefault((group,action),[0,0])
            for seed in (17,42,2026):
                count[0]+=row["扩展561_种子"+str(seed)] in ("踢人","推人")
                count[1]+=1
    new_counts={(g,a):v[g][2:4] for a,v in new_actions.items() for g in (0,1)}
    for label,counts in [("原四类",old_counts),("新增四类",new_counts)]:
        assert len(counts)==8
        lo,hi=[sum(100*n/den for (g,_),(n,den) in counts.items() if g==group)/4 for group in (0,1)]
        lines.append(f"{label}动作等权的误报率为 {lo:.2f}% 和 {hi:.2f}%，低比例组减较高比例组为 {lo-hi:+.2f} 个百分点。")
if Path(audit["source"]).name.endswith(("_逐段配对修订稿.docx","_图表与方法修订稿.docx")):
    from paired_transition_audit import export_transitions
    pair_check=export_transitions(out)
    new,old=pair_check["新增"],pair_check["消除"]
    if new["次数"]!=strata["low_FP"]["new"]+strata["high_FP"]["new"] or old["次数"]!=strata["low_FP"]["gone"]+strata["high_FP"]["gone"]:
        raise ValueError("逐段迁移明细与表2配对核对不一致。")
    lines.extend(["",f"新增{new['次数']}次、涉及{new['不同片段数']}段，其中{new['原版判错其他正常动作次数']}次基线已判错为其他正常动作。消除{old['次数']}次、涉及{old['不同片段数']}段，扩展版在{old['扩展版判对原动作次数']}次判断中恢复原动作。","每次变化的原档、种子、真值、两版预测及图7资格见“误报迁移_逐段逐种子.csv”。“误报迁移_核对.json”按原档去重，并与生成图7的两个案例交叉核对。"])
if "附表F" in audit["cells_checked"]:
    lines.append("图7和附图B由本次预测绘制。审稿修订补算.json记录选例原档、每帧保留点数、两种预算筛选、分组漏检次数及附表F的折外预测比较。")
if os.environ["PAPER_MODE"]=="full":
    body=read("body_retraining.json")
    lines+=["","重新训练核对"]
    for seed,v in body.items():
        lines.append(f"种子 {seed} 重新训练 {v['epochs']} 轮，最佳轮次 {v['new_best_epoch']}，权重最大绝对差 {v['max_weight_diff']:.3g}，变化的航拍预测标签数 {v['changed_clip_labels']}。")
    lines.append("几何模型和推人复判器重新拟合，结果详见 geometry_checks.json 与“推人复判重拟合”。")
    if any(v["changed_clip_labels"] or v["epochs"]!=30 for v in body.values()):
        lines.append("注意：重新训练与归档结果存在差异，请查看 body_retraining.json。")
(out/"复测摘要.txt").write_text("\n".join(lines)+"\n",encoding="utf-8-sig")
if audit["disagreements"]:
    raise RuntimeError("检测到表格差异，详见 manuscript_audit.json")
print("\n".join(lines))
