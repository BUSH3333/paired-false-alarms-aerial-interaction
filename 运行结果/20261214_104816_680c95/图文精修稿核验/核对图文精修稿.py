"""从现有完整复测记录核验精修稿，不重训网络。默认只核查，加 --figures 在新目录重画10幅统计图。"""
from pathlib import Path
import sys, tempfile, os, subprocess, hashlib, json, shutil, argparse
from datetime import datetime

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures',action='store_true')
    parser.add_argument('--run',type=Path,default=here.parent)
    parser.add_argument('--paper',type=Path,default=None)
    args=parser.parse_args()
    r=args.run.resolve()
    kit=r.parents[1]
    base=kit.parent
    src=args.paper or (base/'航拍双人交互误报迁移与推人漏检的回顾性分析_图文精修稿.docx')
    if not src.is_file() and not args.paper:
        src=kit/'paper'/src.name
    src=src.resolve(strict=True)
    env=dict(os.environ,PAPER_DOCX=str(src),PYTHONUTF8='1',PYTHONIOENCODING='utf-8',
             PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='2')
    needed=['分层复核.json','同动作跨库复核.json','前端对照/counts.json','新增正常动作/normal_counts.json',
            '审稿修订补算.json','inference_checks.json','work/fit.npz','work/fresh_evaluation.npz','work/evaluation.npz']
    with tempfile.TemporaryDirectory() as tmp:
        td=Path(tmp)
        env['PAPER_RUN_DIR']=str(td)
        for n in needed:
            (td/n).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(r/n,td/n)
        subprocess.run([sys.executable,'-B',str(kit/'steps/audit_manuscript.py')],env=env,cwd=kit,check=True)
        data=json.loads((td/'manuscript_audit.json').read_text(encoding='utf-8'))
        n=sum(data['cells_checked'].values())
        if data['disagreements'] or n!=328 or len(data['cells_checked'])!=11 or data['source_document_sha256']!=sha(src):
            raise ValueError('核对发现差异，请检查输入版本及表格。')
        for name in ['航拍212段逐段预测.csv','29个配置复测.csv']:
            if sha(r/name)!=sha(td/name):
                raise ValueError('CSV 与指定运行记录不同 '+name)
        subprocess.run([sys.executable,'-B',str(here/'derive.py'),str(base),str(r),str(td)],env=env,check=True)
        def delta(left,right):
            if isinstance(left,dict) and left.keys()==right.keys():
                return max([0]+[delta(left[k],right[k]) for k in left])
            if isinstance(left,list) and len(left)==len(right):
                return max([0]+[delta(v,w) for v,w in zip(left,right)])
            if isinstance(left,float) and isinstance(right,float):
                import math
                if not (math.isfinite(left) and math.isfinite(right)):
                    raise ValueError('复算存在非有限数。')
                return abs(left-right)
            if left!=right:raise ValueError('算例字段不同。')
            return 0
        read=lambda n:json.loads((n/'算例依据.json').read_text(encoding='utf-8'))
        err=delta(read(td),read(here))
        print('算例中浮点数的最大绝对差',err)
        if err>1e-12:raise ValueError('算例与存档不符，请检查计算环境和模型。')
        print('\n完成核验，11 张表、328 项数据未发现差异，两份 CSV 和算例与存档一致。')
        print('稿件',src.name,'\nSHA-256',sha(src))
        if args.figures:
            out=here/('重新出图_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            out.mkdir(exist_ok=False)
            subprocess.run([sys.executable,'-B',str(here/'plots.py'),str(base),str(r),str(out)],env=env,check=True)
            print('统计图另存于',out/'统计图')

if __name__=='__main__':
    main()

