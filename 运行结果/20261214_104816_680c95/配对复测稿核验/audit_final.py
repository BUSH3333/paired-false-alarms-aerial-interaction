"""读取完整复测结果，复查配对复测稿。用原有虚拟环境运行，默认取上级复测目录。"""
from pathlib import Path
import hashlib
import json
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile
import numpy as np
from paircheck import audit
from trace_positions import trace

def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=here.parent)
    parser.add_argument('--paper',type=Path)
    parser.add_argument('--out',type=Path,default=here)
    args=parser.parse_args()
    run=args.run.resolve()
    kit=run.parents[1]
    paper=args.paper or next(kit.parent.glob('航拍*配对复测稿.docx'))
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    state=read(run/'run.json')
    assert state['mode']=='full' and state['status']=='complete'
    weights=read(run/'body_retraining.json')
    geometry=read(run/'geometry_checks.json')
    checks=read(run/'inference_checks.json')
    assert len(checks['roles']['evaluation']['metrics'])==29
    assert max(checks['archived_max_probability_error'].values())==0
    assert max(geometry['max_error'].values())==0
    assert len(weights)==3 and all(v['epochs']==30 and v['max_weight_diff']==0 and v['max_probability_diff']==0 and not v['changed_clip_labels'] for v in weights.values())
    with tempfile.TemporaryDirectory() as scratch:
        td=Path(scratch)
        needed=['分层复核.json','同动作跨库复核.json','前端对照/counts.json','新增正常动作/normal_counts.json',
                '审稿修订补算.json','inference_checks.json','work/fit.npz','work/fresh_evaluation.npz','work/evaluation.npz']
        for rel in needed:
            (td/rel).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(run/rel,td/rel)
        env=dict(os.environ,PAPER_RUN_DIR=str(td),PAPER_DOCX=str(paper.resolve()),PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='2')
        env.pop('PYTHONOPTIMIZE',None)
        subprocess.run([sys.executable,'-B',str(kit/'steps/audit_manuscript.py')],env=env,cwd=kit,check=True)
        data=read(td/'manuscript_audit.json')
        assert not data['disagreements'] and data['source_document_sha256']==sha(paper)
        assert len(data['cells_checked'])==11 and sum(data['cells_checked'].values())==328
        for name in ['航拍212段逐段预测.csv','29个配置复测.csv']:
            assert sha(td/name)==sha(run/name)
        shutil.copyfile(td/'manuscript_audit.json',out/'新稿表格核验.json')
    paired=audit(run,out)
    traced=trace(run,out)
    ext=read(out/'外部片段重放.json')
    assert ext['raw_annotations_verified'] and not any(v['differences'] for v in ext['checks'].values())
    assert sum(v['predictions_checked'] for v in ext['checks'].values())==462
    assert all(sha(kit/'assets'/rel)==h for rel,h in ext['sha256'].items())
    imdir=paper.parent/'论文插图_配对复测'
    if not imdir.exists():imdir=kit.parent/'论文插图_配对复测'
    with ZipFile(paper) as doc:
        images=[hashlib.sha256(doc.read(n)).hexdigest() for n in doc.namelist() if n.startswith('word/media/') and n.endswith('.png')]
    expected=[sha(f) for f in (run/'论文插图').glob('*.png') if not f.name.startswith(('图1_','图7_'))]+[sha(f) for f in imdir.glob('*.png')]
    assert len(expected)==13 and sorted(images)==sorted(expected)
    p=paired['主比较']['全部']
    q=paired['同为561段拟合']['逐种子组间变化差_百分点']
    np.testing.assert_allclose(np.round(q,2),[-1.90,1.90,8.57])
    assert traced['齐全但无编号']==296
    carry=checks['roles']['calibration']['push_check']
    assert carry['missed_push']==8 and carry['eligible_push']==4 and carry['recovered']==0
    with np.load(run/'work/fresh_evaluation.npz') as data_eval:
        actual=data_eval['y']
        scores=data_eval['561_pool'][0].argmax(-1)
        assert (scores==actual).sum()==141 and ((actual>=2)&(scores<2)).sum()==6
    report=[
        '航拍双人交互误报迁移与推人漏检的回顾性分析',
        '配对复测稿核验记录',
        '',
        '核验文件　'+paper.name,
        'SHA-256　'+sha(paper),
        '完整复测目录　'+run.name,
        '完整复测程序先按包内原始快照核对。此记录使用同一次重训和推理的输出，重新读取配对复测稿的11张表，并核对正文和附录插图。',
        '',
        '重训与表格',
        'UAV-Human 原始骨架773段，训练侧335、114、112段，测试侧212段。另核对NTU固定机位120段。',
        *[f'种子{seed}从头训练{v["epochs"]}轮，最佳轮次{v["new_best_epoch"]}。与归档相比，权重和预测概率最大绝对差均为0，航拍标签变化0段。' for seed,v in weights.items()],
        '重拟合几何分支和推人复判器。几何六折预测与335段、561段模型参数的最大绝对差为0。复判器参数与冻结阈值均通过数值核验。',
        '重新推理29个配置，核对11张表共328个单元，差异0个。逐段预测表和配置比较表与完整复测输出一致。',
        '13幅插图逐一匹配。图1、7、11对照同目录新图，另外10幅与完整复测生成的插图逐字节一致。',
        '',
        '两种计数与分层',
        '140段正常互动采用3个种子，共420对判断。389对均无、19对持续、6对新增、6对消除。两版各误报25次（5.95%）。',
        '每版至少一个种子误报就计该段一次。117段均无，16段两版都有，4段仅扩展版有，3段仅基线版有。曾误报片段从19段变为20段。',
        '组间误报率变化差按17、42、2026依次为3.81、5.71、13.33个百分点。固定561段拟合后依次为−1.90、1.90、8.57个百分点。',
        '同规模比较的均值为2.86个百分点，95%描述性区间为−1.55至+8.17个百分点。',
        '以25/420为误报预算，561段版概率集成在达标配置中判对141/212段（66.51%），误报6/140段。此处每段仅给一次预测。',
        '训练侧另查8段漏检推人，4段未进入复判，4段进入后均未改判。',
        '',
        '从原始骨架检查关联中断',
        '6,784个采样位置中有5,231个保留全部24个关节。296个关节齐全的位置没有关联编号，涉及83段。',
        '按规则首次触发条件计数，个人匹配代价超限257处、躯干中心过近32处、配对代价差过小7处。',
        '图7的拥抱片段在采样位置24、29触发匹配代价上限，对应原帧113、137（从1起）。上述条件描述算法判定，身份错配仍需人工逐帧核实。',
        '',
        '外部航拍复查',
        '使用归档骨架重放Aeriform 116段候选和Okutama原19段的两套姿态流程。462个逐种子输出（含无标签）均与归档一致。按论文排除6段后，纳入范围共444个输出。',
        '图1与图11用到的三段样例另核对逐帧标注、采样位置与预测。输入采用已有姿态坐标。此次为历史材料复测，独立航拍盲测仍待新样本。',
        '',
        '按原档追溯可打开“正常互动140段_三种子配对.csv”和“关联中断296处.csv”。本文件夹中的audit_final.py使用上级复测结果重新核验，外部对照记录来自replay_external.py。'
    ]
    (out/'配对复测稿_复测摘要.txt').write_text('\n'.join(report)+'\n',encoding='utf-8-sig')
    print('verified',sha(paper),len(images),p['片段内至少一次'])
if __name__=='__main__':main()

