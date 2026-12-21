"""Rerun the aerial interaction study on the frozen participant splits."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

KIT = Path(__file__).resolve().parent
STEPS = [
    ("verify_raw.py", "原始骨架与分组核对"),
    ("retrain_body.py", "三个种子从头训练身体分支"),
    ("refit_geometry.py", "几何分支六折选择与重新拟合"),
    ("replay_predictions.py", "冻结模型推理、29个配置与推人复判"),
    ("check_budget.py", "误报预算与置信区间"),
    ("review_statistics.py", "分层口径、动作构成、图6与外部片段复算"),
    ("external_check.py", "同动作跨库复核与Okutama逐段重放"),
    ("open_normal.py", "四类新增正常动作与主参与者整组复算"),
    ("replay_frontend.py", "双前端外部对照与可见数量重叠核对"),
    ("paired_examples.py", "真实配对案例、折外敏感性与精确误报预算"),
    ("still_review.py", "复算单帧冲突区域的配对计数"),
    ("audit_manuscript.py", "逐格核对论文表格"),
    ("publication_figures.py", "生成正文及附录12幅期刊插图"),
    ("summarize.py", "导出中文复测摘要及表2"),
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    _submit = KIT.parent/"航拍双人交互误报清单更替与推人漏检复核_投稿修订稿.docx"
    _legacy = KIT/"paper"/"航拍双人交互误报迁移与推人漏检的回顾性分析_图表与方法修订稿.docx"
    _default = _submit if _submit.exists() else _legacy
    parser.add_argument("--paper", type=Path, default=_default)
    parser.add_argument("--quick", action="store_true", help="复算原始输入、推理和表格，跳过两项重新训练")
    args = parser.parse_args()
    paper = args.paper.resolve(strict=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = KIT / "运行结果" / (stamp + "_" + uuid.uuid4().hex[:6])
    out.mkdir(parents=True)
    env = dict(os.environ, PAPER_RUN_DIR=str(out), PAPER_DOCX=str(paper),
               PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
               PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="2",
               PAPER_MODE="quick" if args.quick else "full")
    env.pop("PYTHONOPTIMIZE", None)
    state = {"started": datetime.now().isoformat(), "paper": paper.name, "mode":env["PAPER_MODE"],"status":"running","completed":[]}
    state_path = out / "run.json"
    def save():
        state_path.write_text(json.dumps(state,ensure_ascii=False,indent=2), encoding="utf-8")
    save()
    print("结果目录", out, flush=True)
    with (out/"运行日志.txt").open("w",encoding="utf-8") as log:
        try:
            for script,label in STEPS:
                if script=="still_review.py" and paper.name.endswith(("_评审清单修订稿.docx","_问题复核修订稿.docx","_余项修订稿.docx","_逐段配对修订稿.docx","_图表与方法修订稿.docx")):
                    continue
                if script=="publication_figures.py" and paper.name.endswith("_图表与方法修订稿.docx"):
                    script="figures_dec10.py"
                if args.quick and script in {"retrain_body.py","refit_geometry.py"}:
                    continue
                print(label,flush=True)
                log.write("\n"+label+"\n"); log.flush()
                with subprocess.Popen([sys.executable,"-u",str(KIT/"steps"/script)],cwd=KIT,
                        env=env, stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace") as proc:
                    for line in proc.stdout:
                        log.write(line); log.flush()
                        print(line.rstrip()[:320],flush=True)
                    if proc.wait():
                        raise RuntimeError(f"{script} 运行失败，详见 {log.name}")
                state["completed"].append(script);save()
            state["status"]="complete"
        except BaseException as exc:
            state["status"]="failed";state["error"]=str(exc)
            raise
        finally:
            state["finished"]=datetime.now().isoformat();save()
    print("复测完成。详见", out/"复测摘要.txt",flush=True)

if __name__ == "__main__":
    main()
