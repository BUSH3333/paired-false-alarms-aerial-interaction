"""Reproduce the paired cases, miss counts, fold sensitivity and exact budget comparison."""
import csv
import json
import os
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

LABELS = ('踢人','推人','拍背','拥抱','递物','握手')
SEEDS = (17,42,2026)
FRAMES = (0,8,16,24)
EDGES = ((0,1),(1,2),(3,4),(4,5),(0,3),(0,6),(3,9),(6,9),(6,7),(7,8),(9,10),(10,11))
COLORS = ('#246c87','#ba5b34')


def macro_f1(y,probs):
    cm = np.bincount(y * 6 + probs.argmax(axis=1),minlength=36).reshape(6,6)
    den = cm.sum(axis=0) + cm.sum(axis=1)
    return float(100 * np.mean(2 * np.diag(cm) / np.maximum(den,1)))


def fold_summary(path):
    with np.load(path) as data:
        groups, sizes = np.unique(data['groups'],return_counts=True)
        largest = groups[sizes.argmax()]
        included = [('全部六折',np.ones(len(data['y']),bool)),
                    ('去掉最大折',data['groups'] != largest)]
        return [[label,int(mask.sum()),*[f"{macro_f1(data['y'][mask],data[model][mask]):.2f}"
                 for model in ('old_part','old_part_time')]] for label,mask in included]


def select_cases(names,y,q,base,extended):
    for seed_index,seed in enumerate(SEEDS):
        a,b = base[seed_index],extended[seed_index]
        new = np.flatnonzero((q < .5) & (y >= 2) & (a == y) & (b < 2))
        resolved = np.flatnonzero((q >= .5) & (y >= 2) & (a < 2) & (b == y))
        if len(new) and len(resolved):
            return seed, [(int(i),int(a[i]),int(b[i])) for i in
                          [min(indices,key=lambda j:str(names[j])) for indices in (new,resolved)]]
    raise ValueError('当前预测中没有满足两侧选例条件的相同种子')


def configure_plot():
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
                         'axes.unicode_minus':False,'font.size':9,'text.color':'#22323b'})


def plot_cases(path,examples):
    fig = plt.figure(figsize=(8.2,3.85),facecolor='white')
    grid = fig.add_gridspec(2,4,left=.035,right=.985,top=.744,bottom=.13,hspace=.38,wspace=.22)
    for side,(info,data) in enumerate(examples):
        header_x=.035+.49*side
        fig.text(header_x,.945,('（a）低比例组新增误报','（b）较高比例组消除误报')[side],fontsize=11,weight='bold')
        fig.text(header_x,.872,f"真实：{info['真实']}    基线：{info['基线']}    扩展：{info['扩展']}",fontsize=9)
        fig.text(header_x,.817,f"有效关联位置 {info['关联位置']}/32",fontsize=8,color='#54656c')
        # Same limits over all four positions within each clip; mask out unavailable coordinates.
        visible = data[:,2].astype(bool)
        mask = np.zeros_like(visible)
        mask[:,FRAMES,:] = visible[:,FRAMES,:]
        xx,yy = data[:,0][mask],data[:,1][mask]
        center = [(xx.min()+xx.max())/2,(yy.min()+yy.max())/2]
        span = max(np.ptp(xx), np.ptp(yy), .1) * .59
        for j,idx in enumerate(FRAMES):
            ax = fig.add_subplot(grid[j//2,2*side+j%2])
            ax.set_facecolor('#f5f7f7')
            ax.set_title(f"采样 {idx+1} · 原帧 {info['原帧'][j]}",fontsize=8,pad=2)
            for slot,color in enumerate(COLORS):
                present = visible[slot,idx]
                coords = data[slot,:2,idx,:]
                for a,b in EDGES:
                    if present[a] and present[b]:
                        ax.plot(coords[0,[a,b]],coords[1,[a,b]],color=color,lw=1.25,alpha=.9)
                ax.scatter(coords[0,present],coords[1,present],s=9,color=color,zorder=3)
            if not visible[:,idx].any():
                ax.text(.5,.54,'无有效关节',ha='center',va='center',transform=ax.transAxes,color='#63777e',fontsize=8)
            ax.set(xlim=(center[0]-span,center[0]+span),ylim=(center[1]+span,center[1]-span),
                   xticks=[],yticks=[],aspect='equal')
            for spine in ax.spines.values():
                spine.set_edgecolor('#d8dfe0')
    handles=[Line2D([0],[0],marker='o',color=c,lw=1.4,ms=4,label=f'人物槽位 {s}') for s,c in enumerate(COLORS,1)]
    fig.legend(handles=handles,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.015),fontsize=8)
    fig.savefig(path,dpi=300,facecolor='white')
    plt.close(fig)


def budgets(path,metrics):
    scale=420
    records=[]
    for model,m in metrics.items():
        expected=m['fpr']*scale
        if abs(expected-round(expected)) > 1e-8:
            raise ValueError(f'配置的误报率不在420次判断的公共计数尺度上：{model}')
        records.append((model,Fraction(round(expected),scale),m['accuracy']*100))
    baseline=next(fpr for name,fpr,_ in records if name=='335_old')
    limits=[baseline,Fraction(595,10000)]
    summary=[]
    for limit in limits:
        subset=[row for row in records if row[1]<=limit]
        best=max(subset,key=lambda row:row[2])
        summary.append({'上限':str(limit),'配置数':len(subset),'居首':best[0],'准确率':best[2]})
    x=[100*float(fp) for _,fp,_ in records];y=[acc for _,_,acc in records]
    f,ax=plt.subplots(figsize=(7,2.78))
    ax.axvspan(0,float(baseline)*100,color='#e3eeea',alpha=.9)
    ax.axvline(float(baseline)*100,color='#227568',ls='--',lw=1)
    ax.scatter(x,y,c=['#13695c' if fp<=baseline else '#7e8f99' for _,fp,_ in records],s=22,edgecolor='white',lw=.35)
    best=next(r for r in records if r[0]==summary[0]['居首'])
    ax.scatter([100*float(best[1])],[best[2]],color='#b4542d',marker='D',s=34,zorder=5)
    ax.annotate('561段三种子集成',xy=(100*float(best[1]),best[2]),xytext=(1,4),
                textcoords='offset points',ha='left',fontsize=8,color='#984320')
    ax.text(.98,.035,'阴影上限取原基线 25/420',transform=ax.transAxes,ha='right',va='bottom',fontsize=8)
    ax.set(xlim=(0,max(x)*1.055),ylim=(min(y)-2,max(y)+2.8),xlabel='正常互动误报率（%）',ylabel='六类准确率（%）')
    ax.grid(axis='y',alpha=.22,lw=.5);ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    f.tight_layout(pad=.7);f.savefig(path,dpi=300,facecolor='white');plt.close(f)
    return summary


def build(kit,run,out):
    configure_plot()
    with np.load(run/'work/fresh_evaluation.npz') as pred,np.load(run/'work/evaluation.npz') as inp:
        np.testing.assert_array_equal(pred['names'],inp['names'])
        y,q,names = pred['y'],pred['q'],pred['names']
        a=pred['335_old'].argmax(-1);b=pred['561_old_part_time'].argmax(-1)
        seed,chosen=select_cases(names,y,q,a,b)
        examples=[]
        for i,old,new in chosen:
            x=inp['x'][i]
            info={'原档':str(names[i]),'种子':seed,'真实':LABELS[y[i]],'基线':LABELS[old],'扩展':LABELS[new],
                  '关联位置':int((inp['sid'][i]>=0).sum()),'原帧':(inp['time'][i,list(FRAMES)].astype(int)+1).tolist(),
                  '每槽位点数':x[:,2][:,FRAMES,:].sum(2).astype(int).tolist()}
            examples.append((info,x))
        plot_cases(out/'图7_配对骨架案例.png',examples)
        missed=[]
        for group,mask in [('低',q<.5),('较高',q>=.5)]:
            part=b[:,mask&(y<2)]
            missed.append([group,part.shape[1],int((part>=2).sum()),part.size])
    inf=json.loads((run/'inference_checks.json').read_text(encoding='utf-8'))
    fpath=kit/'assets/interaction_temporal_v1/run/oof_predictions.npz'
    budget=budgets(out/'附图B_准确率与精确预算.png',inf['roles']['evaluation']['metrics'])
    stats={'案例':[info for info,_ in examples],'漏检':missed,'选型敏感性':fold_summary(fpath),'预算':budget}
    (out/'审稿修订补算.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    run=Path(os.environ['PAPER_RUN_DIR'])
    build(Path(__file__).resolve().parents[1],run,run)

