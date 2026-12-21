from pathlib import Path
import os, sys, tempfile, hashlib, json
import numpy as np
from collections import Counter
KIT = Path(__file__).resolve().parents[1]
ROOT = KIT / 'assets'
BASE = ROOT / 'core_validation_v1'
OUT = Path(os.environ['PAPER_RUN_DIR'])
TEMP = OUT / 'work'
TEMP.mkdir(exist_ok=True)
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

import csv,re,zipfile
from xml.etree import ElementTree as ET
from statistics import correlation
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
sys.path[:0]=[str(KIT/'fusion_review'),str(ROOT/'interaction_temporal_v1')]
from evaluate_fusion import choose,paired,performance
from compare_archived import CORE
from features import part_series
import warnings
warnings.filterwarnings('ignore',category=RuntimeWarning)
source=Path(os.environ['PAPER_DOCX'])
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
with zipfile.ZipFile(source) as z: doc=ET.fromstring(z.read('word/document.xml'))
def table_map(document):
    result = {}
    caption = ''
    for item in document.find('w:body',ns):
        if item.tag.endswith('}p'):
            caption = ''.join(item.itertext()) if not item.findall('.//w:t',ns) else ''.join(t.text or '' for t in item.findall('.//w:t',ns))
        elif item.tag.endswith('}tbl'):
            match = re.match(r'^((?:附表|表)[0-9A-Z]+)\s', caption.strip())
            if not match or match[1] in result:
                raise ValueError(f'表题缺失或重复：{caption}')
            result[match[1]] = [[ ''.join(t.text or '' for t in c.findall('.//w:t',ns)) for c in r.findall('w:tc',ns)] for r in item.findall('w:tr',ns)]
    return result
by_caption=table_map(doc)
ranking='附表D' if '附表D' in by_caption else '表3'
keys=['表1','表2',ranking,'附表A','附表B']
keys.extend(k for k in ('附表C','附表E','附表F') if k in by_caption)
if '表3' in by_caption and ranking != '表3':
    keys.append('表3')
if source.name.endswith('_跨库复核稿.docx') and '表3' not in keys:
    raise ValueError('缺少同动作跨库复核表')
if '附表G' in by_caption:keys.append('附表G')
if source.name.endswith('_公开航拍对照稿.docx') and '附表G' not in keys:raise ValueError('缺少四类新增动作表')
if '表4' in by_caption:keys.append('表4')
if source.name.endswith('_公开航拍对照稿.docx') and '表4' not in keys:raise ValueError('缺少输入前端对照表')
if '附表H' in by_caption:
    keys.append('附表H')
if source.name.endswith('_单帧输入核查稿.docx') and not {'表4','附表G','附表H'} <= set(keys):
    raise ValueError('缺少外部输入核查表')
if source.name.endswith(('_评审清单修订稿.docx','_问题复核修订稿.docx','_余项修订稿.docx','_逐段配对修订稿.docx','_图表与方法修订稿.docx')) and set(keys)!={*('表'+str(i) for i in range(1,5)),*('附表'+letter for letter in 'ABCDEFG')}:
    raise ValueError('评审清单修订稿的表格目录不一致')
if set(keys)!=set(by_caption):
    raise ValueError('存在尚未纳入核对的表格')
if source.name.endswith('_投稿完善稿.docx') and set(keys)!={'表1','表2','附表A','附表B','附表C','附表D','附表E'}:
    raise ValueError('投稿完善稿缺少预定表格')
if source.name.endswith('_审稿复核修订版.docx') and set(keys)!={'表1','表2','附表A','附表B','附表C','附表D','附表E','附表F'}:
    raise ValueError('审稿复核修订版缺少预定表格')
tables=[by_caption[k] for k in keys]
# 附表H在新稿中已从"单帧输入核查表"改为"身体分支结构与训练设置表"（项目/实现与参数）。
# 按表头识别其类型，供下方核对逻辑分支使用。
appendix_h_kind = None
if '附表H' in by_caption:
    _h_header = by_caption['附表H'][0]
    if len(_h_header) >= 2 and _h_header[0].strip() == '项目' and '实现' in _h_header[1]:
        appendix_h_kind = 'training_settings'
    else:
        appendix_h_kind = 'single_frame'
inf=read(OUT/'inference_checks.json')
scores=inf['roles']['evaluation']['metrics']
with np.load(TEMP/'fresh_evaluation.npz') as f: d=dict(f)
q,y,person,valid=d['q'],d['y'],d['person'],d['valid']
labels=['踢人','推人','拍背','拥抱','递物','握手']
manifest=read(BASE/'manifest.json');rows=[r for r in manifest if r['split']=='evaluation']
with np.load(TEMP/'evaluation.npz') as f:
    vis=f['x'][:,:,2].mean((1,2,3));np.testing.assert_array_equal(q,(f['sid']>=0).mean(1))
N=len(np.unique(person)); gid=np.unique(person,return_inverse=True)[1]
probe=np.random.default_rng(20261118).multinomial(N,np.full(N,1/N),10000)
def bounds(x):return np.nanpercentile(x,[2.5,97.5]).tolist()
strata={}
for name in ['335_old','561_old']:
    a=d[name].argmax(-1)<2;b=d['561_old_part_time'].argmax(-1)<2
    for cut in (.4,.5,.6):
        rd={}; draws={}
        for group,mask in [('low',q<cut),('high',q>=cut)]:
            for m,kind in [('FP',y>=2),('TP',y<2)]:
                use=kind&mask; aa=a[:,use];bb=b[:,use]
                num=np.bincount(gid[use],weights=(bb.astype(float)-aa).mean(0),minlength=N)
                den=np.bincount(gid[use],minlength=N)
                db=probe@den
                samp=np.divide(100*(probe@num),db,out=np.full(len(db),np.nan),where=db>0)
                t=f'{group}_{m}';draws[t]=samp
                rd[t]={'n':int(use.sum()),'people':int((den>0).sum()),'a':aa.sum(1).tolist(),'b':bb.sum(1).tolist(),'distinct':[int(aa.any(0).sum()),int(bb.any(0).sum())],'new':int((~aa&bb).sum()),'gone':int((aa&~bb).sum()),'diff_points':float(100*num.sum()/den.sum()),'ci_points':bounds(samp)}
        for m in ('FP','TP'):
            rd[m+'_interaction']={'points':rd['low_'+m]['diff_points']-rd['high_'+m]['diff_points'],'ci_points':bounds(draws['low_'+m]-draws['high_'+m])}
        strata[f'{name}_{cut}']=rd
threshold=strata['335_old_0.5']
model1=['335_old','335_old_part_time','561_old','561_old_part_time','561_old_part_time_only']
model3=['legacy_core','ctrgcn','evidence_mask','335_old_only','335_old','335_pool','561_old_part_time','561_old_part_only','561_old_part_time_only','561_weight','561_pool']
metric1=['accuracy','macro_f1','precision','recall','focus_f1','auc','fpr'];metric3=['accuracy','macro_f1','recall','fpr']
checks=[];disagreements=[]
def cell(t,r,c,val):
    actual=tables[t][r][c].strip()
    expect=f'{val*100:.2f}' if isinstance(val,float) else str(val)
    checks.append(t)
    if actual!=expect:disagreements.append({'table':keys[t],'row':tables[t][r][0],'column':tables[t][0][c],'paper':actual,'recalculated':expect})
for i,k in enumerate(model1,1):
    for j,m in enumerate(metric1,1):cell(0,i,j,scores[k][m])
for i,key in enumerate(['low_FP','high_FP','low_TP','high_TP'],1):
    ss=threshold[key];cell(1,i,1,ss['n'])
    pairs=list(zip(ss['a'],ss['b']))+[ss['distinct']]
    for j,(a,b) in enumerate(pairs,2):cell(1,i,j,f'{a} → {b}')
for i,k in enumerate(model3,1):
    cell(2,i,1,561 if k.startswith('561') else 335)
    for j,m in enumerate(metric3,2):cell(2,i,j,scores[k][m])
    cell(2,i,6,'是' if k in inf['within_budget'] else '否')
for i,k in enumerate(CORE,1):
    cell(3,i,1,f"{inf['model_parameter_counts'][k]:,}")
    for j,m in enumerate(metric3,2):cell(3,i,j,scores[k][m])
    for j,v in enumerate(inf['appendix'][k],1):cell(4,i,j,v)
review=read(OUT/'分层复核.json')
if '附表C' in keys:
    for index,(action,values) in enumerate(zip(('握手','拥抱','合计'),review['Aeriform']['附表C']),1):
        for column,value in enumerate([action,*values]):
            cell(keys.index('附表C'),index,column,value)
if '附表E' in keys:
    for index,(action,groups) in enumerate(review['按动作'].items(),1):
        values=[action]
        for g in groups:
            values.extend((g['片段'],f"{g['误报']}/{g['判断']}",f"{100*g['误报']/g['判断']:.2f}"))
        for column,value in enumerate(values):
            cell(keys.index('附表E'),index,column,value)
if '表3' in keys and ranking != '表3':
    for row, values in enumerate(read(OUT/'同动作跨库复核.json')['表3'],1):
        for col, value in enumerate(values):
            cell(keys.index('表3'),row,col,value)
if '附表H' in keys:
    if appendix_h_kind == 'training_settings':
        # 新稿附表H为训练设置说明表，绝大多数行为文字描述，无法逐格数值核对。
        # 唯一可核对的是末行"实际选中轮次"：种子17/42/2026 对应 19/30/26 轮。
        # 完整复测会生成 body_retraining.json，据此逐项核对；快速复测跳过重训，
        # 没有该文件，则只核对表头结构，避免误报。
        h_i = keys.index('附表H')
        h_tbl = tables[h_i]
        _last = [c.strip() for c in h_tbl[-1]]
        if '实际选中轮次' in _last[0]:
            retrain_path = OUT/'body_retraining.json'
            if retrain_path.exists():
                br = read(retrain_path)
                expect = '、'.join(f"{s}选中第{br[s]['new_best_epoch']}轮" for s in ('17','42','2026'))
                for seed in ('17','42','2026'):
                    checks.append(h_i)
                actual = _last[1]
                if expect not in actual:
                    # 允许论文用逗号或顿号分隔，逐种子核对出现即可
                    for seed in ('17','42','2026'):
                        token = f"{seed}选中第{br[seed]['new_best_epoch']}轮"
                        if token not in actual:
                            disagreements.append({'table':'附表H','row':'实际选中轮次','column':'实现与参数',
                                                  'paper':actual,'recalculated':token})
                print('附表H训练设置表：选中轮次核对', expect, flush=True)
            else:
                print('附表H训练设置表：快速复测无重训记录，跳过选中轮次核对', flush=True)
        else:
            print('附表H训练设置表：未找到"实际选中轮次"行，仅核对表头', flush=True)
    else:
        # 旧稿附表H为单帧输入核查表（整图/标注框裁剪，2行×5列）
        for row,values in enumerate(read(OUT/'单帧输入核查/counts.json')['table'],1):
            for col,value in enumerate(values):
                cell(keys.index('附表H'),row,col,value)
if '附表G' in keys:
    n=read(OUT/'新增正常动作/normal_counts.json')
    for row,(label,(lo,hi)) in enumerate([*n['by_action'].items(),('合计',n['overall'])],1):
        for col,v in enumerate([label,lo[0],f'{lo[2]}/{lo[3]}',hi[0],f'{hi[2]}/{hi[3]}',f'{lo[4]}/{hi[4]}']):cell(keys.index('附表G'),row,col,v)
if '表4' in keys:
    for row, values in enumerate(read(OUT/'前端对照/counts.json')['表4'],1):
        for col,value in enumerate(values):cell(keys.index('表4'),row,col,value)
if '附表F' in keys:
    # 新稿附表F在"段数"后新增"人数"列，列布局随版本变化。
    # 按表头名称定位"段数/双核/三核"三列，避免硬编码列号导致假差异。
    f_i = keys.index('附表F')
    f_header = [c.strip() for c in tables[f_i][0]]
    def f_col(name):
        for idx, h in enumerate(f_header):
            if h.startswith(name):
                return idx
        return None
    col_seg = f_col('段数'); col_dual = f_col('双核'); col_tri = f_col('三核')
    for row,values in enumerate(read(OUT/'审稿修订补算.json')['选型敏感性'],1):
        # values = [计分范围, 段数, 双核, 三核]
        cell(f_i,row,0,values[0])
        for val, col in zip(values[1:], (col_seg, col_dual, col_tri)):
            if col is not None:
                cell(f_i,row,col,val)
with (OUT/'航拍212段逐段预测.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f)
    w.writerow(['原档路径','主参与者','拍摄日期编码','真实动作','有效关联帧比例','关节可见比例','分层','基线335_种子17','基线335_种子42','基线335_种子2026','扩展561_种子17','扩展561_种子42','扩展561_种子2026','集成561'])
    for i,r in enumerate(rows):
        idx=[d[k][:,i].argmax(-1).tolist() for k in ('335_old','561_old_part_time','561_pool')]
        w.writerow([r['name'],r['person'],r['day'],labels[y[i]],q[i],round(float(vis[i]),7),'低' if q[i]<.5 else '较高']+[labels[j] for v in idx for j in v])
with (OUT/'29个配置复测.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f);w.writerow(['配置','说明','几何或训练拟合数','准确率%','宏F1%','踢推精确率%','踢推召回%','踢推F1%','AUC%','正常误报率%','历史误报预算内'])
    desc=read(KIT/'fusion_review/algorithm_comparison.json')['methods']
    for k,m in sorted(scores.items(),key=lambda v:-v[1]['accuracy']):
        w.writerow([k,desc[k]['title'],desc[k]['fit_count']]+[round(m[key]*100,6) for key in metric1]+['是' if k in inf['within_budget'] else '否'])
with TemporaryDirectory(dir=TEMP) as td:
    pp=Path(td);choose(ROOT,pp);oof=read(pp/'fusion_selection.json')
max_change=np.zeros(3)
with np.load(TEMP/'fit.npz') as ff:
    for x in ff['x']:
        p=part_series(x);swap=x.copy();swap[:,:,8:20]=x[::-1,:,8:20];rot=x.copy();rot[:,0],rot[:,1]=-x[:,1],x[:,0]
        for j,var in enumerate([swap,rot,x[:,:,:,[3,4,5,0,1,2,9,10,11,6,7,8]]]):
            v=part_series(var);np.testing.assert_array_equal(np.isfinite(v),np.isfinite(p));max_change[j]=max(max_change[j],np.nanmax(np.abs(p-v),initial=0))
conf=d['561_old_part_time'].max(-1).mean(0)
meta={'source':str(source),'source_document_sha256':sha(source),'cells_checked':{k:checks.count(i) for i,k in enumerate(keys)},'disagreements':disagreements,'strata':strata,'development_weight':oof['selected_weight'],'weight4_oof':oof['oof_metrics']['4'],'weight16_oof':oof['oof_metrics']['16'],'visibility_pct':[float(100*vis[q<.5].mean()),float(100*vis[q>=.5].mean())],'spearman':[float(correlation(q.tolist(),v.tolist(),method='ranked')) for v in (vis,np.array([r['native_frames'] for r in rows]),conf)],'part_features_max_changes':max_change.tolist()}
meta['weight_minus_single_ci']=paired(y,valid,person,d['561_old_part_time'],d['561_weight'])
pr=d['561_old_part_time'].argmax(-1)
meta['confusion_counts']=sum(np.bincount(6*y+pred,minlength=36).reshape(6,6) for pred in pr).tolist()
save(OUT/'manuscript_audit.json',meta)
print('cells',meta['cells_checked'],'differences',disagreements,'strata',threshold,'q',meta['spearman'],flush=True)

