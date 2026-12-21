"""Draw the 12 manuscript figures from a completed reproduction run."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

INK = '#173341'
MUTED = '#48626d'
TEAL = '#006c70'
LIGHT = '#d9eae7'
BLUE = '#426b88'
RUST = '#a5482b'
GRID = '#d5dfe0'
PAPER = '#f5f8f7'
LABELS = ['踢人', '推人', '拍背', '拥抱', '递物', '握手']
WIDTH = 7.2
SIZES = [(15.72,8.88),(15.7,6.37),(14.4,4.39),(15.67,5.58),(15.7,5.95),
         (15.45,5.55),(15.55,7.3),(14.83,6.43),(15.7,5.57),(15.45,4.9),
         (15.7,8.28),(15.54,6.62)]
NAMES = ['图1_识别与复核','图2_样本构成','图3_几何表示','图4_误报率与召回率',
         '图5_分界敏感性','图6_误报回查','图7_配对骨架','图8_混淆矩阵',
         '图9_固定机位评价','图10_推人复判','附图A_融合系数','附图B_候选配置']

def configure():
    for f in ('msyh.ttc','msyhbd.ttc'):
        path = Path('C:/Windows/Fonts')/f
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
                         'font.size':9.2,'axes.labelcolor':INK,'text.color':INK,'axes.edgecolor':GRID,
                         'xtick.color':MUTED,'ytick.color':MUTED,'axes.unicode_minus':False,
                         'figure.facecolor':'white','savefig.facecolor':'white','axes.linewidth':.7})
def canvas(i):
    width,height=SIZES[i-1]
    return plt.figure(figsize=(WIDTH,WIDTH*height/width))
def put(fig,x,y,s,sz=9,**kwargs):
    return fig.text(x,y,s,ha=kwargs.pop('ha','center'),va=kwargs.pop('va','center'),fontsize=sz,**kwargs)
def caption(fig,x,letter,title):
    put(fig,x,.040,'（'+letter+'）'+title,9.8,weight='bold')
def rule(fig,x1,y1,x2,y2,color=GRID,lw=.8,**kw):
    fig.add_artist(Line2D([x1,x2],[y1,y2],transform=fig.transFigure,color=color,lw=lw,**kw))
def box(fig,x,y,w,h,fc=PAPER,ec='none',rounding=.009):
    fig.add_artist(FancyBboxPatch((x,y),w,h,transform=fig.transFigure,
                   boxstyle=f'round,pad=0,rounding_size={rounding}',facecolor=fc,edgecolor=ec,lw=.7,zorder=-1))
def arrow(fig,x1,y1,x2,y2,dash=False):
    fig.add_artist(FancyArrowPatch((x1,y1),(x2,y2),transform=fig.transFigure,arrowstyle='-|>',mutation_scale=8,
                   color=RUST if dash else MUTED,linewidth=.9,linestyle='--' if dash else '-',shrinkA=1,shrinkB=1))
def axis(fig,pos,grid='y'):
    a=fig.add_axes(pos);a.spines[['top','right']].set_visible(False)
    a.tick_params(length=0,pad=3,labelsize=8.3)
    if grid: a.grid(axis=grid,color=GRID,lw=.55);a.set_axisbelow(True)
    return a
def save(fig,out,n):
    fig.savefig(out/(NAMES[n-1]+'.png'),dpi=340)
    plt.close(fig)
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def csv_rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def legend(fig,items,y=.965):
    handles=[Line2D([],[],color=c,marker=m,ms=5,markerfacecolor='white' if open_marker else c,
                    linestyle='none',label=lab) for lab,c,m,open_marker in items]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,y),ncol=len(items),frameon=False,
               handlelength=1,handletextpad=.35,columnspacing=2,fontsize=8.3)
def macro_f1(y,p):
    c=np.bincount(6*y+p.argmax(axis=-1),minlength=36).reshape(6,6)
    return (200*np.diag(c)/np.maximum(1,c.sum(0)+c.sum(1))).mean()

def workflow(out):
    fig=canvas(1)
    centers=[.166,.500,.834]
    for x,scope,c in zip(centers,['六类动作识别','官方测试侧','训练侧复核组'],[BLUE,TEAL,RUST]):
        rule(fig,x-.146,.949,x+.146,.949,c,2.3)
        put(fig,x,.888,scope,9,color=c,weight='bold')
    rule(fig,.333,.13,.333,.90);rule(fig,.667,.13,.667,.90)
    def node(x,y,w,h,primary,secondary='',color=INK,shade=PAPER):
        box(fig,x-w/2,y-h/2,w,h,shade)
        put(fig,x,y+(.028 if secondary else 0),primary,10,weight='bold',color=color)
        if secondary: put(fig,x,y-.035,secondary,8,color=MUTED)
    a,b,c=centers
    node(a,.73,.28,.145,'双人骨架','32个采样位置')
    arrow(fig,a,.655,a,.601)
    box(fig,a-.14,.38,.28,.222,'#eaf1f6')
    put(fig,a,.553,'身体分支  ·  ST-GCN-lite',8.8,weight='bold',color=BLUE)
    rule(fig,a-.113,.506,a+.113,.506,'#c6d7df')
    put(fig,a,.469,'几何分支',8.8,weight='bold',color=BLUE)
    put(fig,a,.409,'原几何、部位几何与时序核',7.7,color=MUTED)
    arrow(fig,a,.382,a,.31)
    node(a,.22,.28,.16,'融合两路分数','取分数最高的动作')
    node(b,.73,.28,.145,'正常互动触发提示','模型判定为踢人或推人')
    arrow(fig,b,.655,b,.60)
    node(b,.515,.28,.15,'按关联比例分组','比较两版的组内误报率',color=TEAL,shade='#e3f0ed')
    arrow(fig,b,.433,b,.31,True)
    node(b,.22,.28,.16,'回看判定改变的片段','检查槽位与关联断点')
    node(c,.73,.28,.145,'真实推人未提示','按筛选条件回溯漏检')
    arrow(fig,c,.655,c,.60)
    node(c,.515,.28,.15,'核对候选筛选','初判类别与时序窗口',color=RUST,shade='#f7ece6')
    arrow(fig,c-.065,.433,c-.065,.31,True);arrow(fig,c+.065,.433,c+.065,.31,True)
    node(c-.072,.22,.14,.16,'未入选','查筛选条件')
    node(c+.073,.22,.14,.16,'进入复判','查二次评分')
    for x,l,t in zip(centers,'abc',['双人骨架识别','正常互动误报','推人漏检复判']):caption(fig,x,l,t)
    save(fig,out,1)

def composition(kit,out):
    f=canvas(2)
    rows=read(kit/'assets/core_validation_v1/manifest.json')
    ext=read(kit/'assets/core_validation_v1/external_manifest.json')
    tr=[r for r in rows if r['official']=='train'];ev=[r for r in rows if r['official']!='train']
    counts=Counter(r['split'] for r in tr)
    datasets=[(tr,'UAV-Human',['拟合组','开发组','复核组'],[counts[k] for k in ('fit','selection','calibration')],[BLUE,TEAL,RUST],'航拍训练侧'),
             (ev,'UAV-Human',['正常互动','踢推'],[sum(r['target']>=2 for r in ev),sum(r['target']<2 for r in ev)],[TEAL,RUST],'航拍测试侧'),
             (ext,'NTU RGB+D',['正常互动','踢推'],[sum(r['target']>=2 for r in ext),sum(r['target']<2 for r in ext)],[TEAL,RUST],'固定机位评价')]
    for i,(data,src,labs,ns,cols,title) in enumerate(datasets):
        x=.02+i*.333; w=.289; n=len(data)
        assert sum(ns)==n
        put(f,x,.927,src,9,color=MUTED,ha='left')
        put(f,x,.76,str(n),26,weight='bold',ha='left');put(f,x+.123,.729,'段',9,ha='left')
        if i:put(f,x+w,.754,f"{len({r['person'] for r in data})}名主参与者",8,color=MUTED,ha='right')
        left=x
        for v,col in zip(ns,cols):
            frac=w*v/n;f.add_artist(Rectangle((left,.607),frac,.077,transform=f.transFigure,facecolor=col,edgecolor='white',lw=.65));left+=frac
        for j,(label,v,col) in enumerate(zip(labs,ns,cols)):
            y=.49-.13*j;rule(f,x,y,x+.014,y,col,3)
            put(f,x+.023,y,label,8.6,ha='left')
            put(f,x+w,y,f'{v}段  ·  {v/n:.1%}',8.5,ha='right')
        if i<2:rule(f,x+.307,.165,x+.307,.935)
        caption(f,x+w/2,'abc'[i],title)
    save(f,out,2)

def x_title(ax,title,size):
    ax.set_xlabel(title,loc='right',labelpad=4.2,fontsize=size,color=INK)
def geometry(kit,out):
    f=canvas(3)
    with np.load(kit/'assets/interaction_temporal_v1/run/oof_predictions.npz') as dat:
        vals=[macro_f1(dat['y'],dat[k]) for k in ('old','part','old_part','old_part_time')]
    a=axis(f,[.27,.29,.64,.61],'x');a.spines[['left','bottom']].set_visible(False)
    for idx,val in enumerate(vals):
        row=3-idx;col=TEAL if idx==3 else BLUE
        a.plot([75,val],[row,row],color=LIGHT,lw=2.8,solid_capstyle='round')
        a.scatter([val],[row],s=42,color=col,marker='D' if idx==3 else 'o',zorder=3)
        a.annotate(f'{val:.2f}',(val,row),(8,0),textcoords='offset points',va='center',fontsize=9.3,color=col,weight='bold')
    a.set(xlim=(74.9,85.1),ylim=(-.42,3.42),xticks=[75,77.5,80,82.5,85],yticks=[3,2,1,0],
          yticklabels=['原几何','仅部位几何','原几何＋部位几何','原几何＋部位几何＋时序'])
    x_title(a,'折外宏F1（%）',9.2)
    save(f,out,3)

def grouped(audit,out):
    f=canvas(4);s=audit['strata']['335_old_0.5']
    legend(f,[('基线融合 · 335段',BLUE,'o',True),('扩展融合 · 561段',TEAL,'D',False)],.94)
    for i,(key,lim,ticks,title) in enumerate([('FP',25,[0,5,10,15,20,25],'正常互动误报率'),('TP',100,[0,25,50,75,100],'踢推召回率')]):
        a=axis(f,[.102+i*.49,.34,.345,.44],'x');a.spines[['left','bottom']].set_visible(False)
        for j,grp in enumerate(('low','high')):
            d=s[grp+'_'+key]; v,w=[100*sum(d[k])/(3*d['n']) for k in ('a','b')];y=1-j
            a.plot([v,w],[y,y],color=MUTED,lw=1)
            a.scatter(v,y,s=35,facecolor='white',edgecolor=BLUE,zorder=4);a.scatter(w,y,s=30,marker='D',color=TEAL,zorder=4)
            for val,off,col in ((v,9,BLUE),(w,-10,TEAL)):
                a.annotate(f'{val:.2f}',(val,y),(0,off),textcoords='offset points',ha='center',va='center',fontsize=8.4,color=col)
        a.set(ylim=(-.53,1.53),xlim=(-.025*lim,lim*1.01),xticks=ticks,xticklabels=[str(t)+'%' for t in ticks],yticks=[1,0],yticklabels=['q < 0.5','q ≥ 0.5'])
        x_title(a,title+'（%）',8.6)
        caption(f,.27+i*.49,'ab'[i],['正常互动','踢人与推人'][i])
    save(f,out,4)

def thresholds(audit,out):
    f=canvas(5);s=audit['strata']
    put(f,.012,.95,'误报率变化（百分点）',8.5,ha='left',color=MUTED)
    cutoffs=[.4,.5,.6];ds=[s['335_old_'+str(c)] for c in cutoffs]
    for i,(key,col,title) in enumerate([('low_FP',BLUE,'低比例组'),('high_FP',RUST,'较高比例组'),('FP_interaction',TEAL,'两组变化之差')]):
        a=axis(f,[.062+i*.329,.297,.265,.553]);a.spines['left'].set_visible(False);a.axhline(0,color=MUTED,lw=.8)
        for j,d in enumerate(ds):
            item=d[key]; v=item.get('points',item.get('diff_points')); lo,hi=item['ci_points']
            a.errorbar(j,v,[[v-lo],[hi-v]],color=col,marker=['o','s','D'][i],capsize=3.7,ms=4,lw=1.15)
            a.annotate(f'{v:+.2f}',(j,v),(4,4 if v>0 else -2),textcoords='offset points',fontsize=7.6,color=col)
        a.set(xlim=(-.49,2.72),ylim=(-7,16),yticks=[-5,0,5,10,15],xticks=range(3),
              xticklabels=[f"{c:.1f}\n{d['low_FP']['n']}/{d['high_FP']['n']}" for c,d in zip(cutoffs,ds)])
        caption(f,.19+i*.329,'abc'[i],title)
    save(f,out,5)


def retrieval(run,out):
    f=canvas(6);rows=csv_rows(run/'图6_回查.csv');dates=csv_rows(run/'图6_日期.csv')
    a=axis(f,[.072,.34,.357,.463]); x=np.arange(len(rows))
    for i,(prefix,col,m) in enumerate([('关联',TEAL,'o'),('可见',RUST,'s')]):
        lo=np.array([int(r[prefix+'最少']) for r in rows]);hi=np.array([int(r[prefix+'最多']) for r in rows]);middle=(lo+hi)/2
        a.errorbar(x+(-.095 if i==0 else .095),middle,[middle-lo,hi-middle],fmt=m,color=col,capsize=3.7,ms=4.2,lw=1.2)
    a.set(xticks=x,xticklabels=[r['回查段数'] for r in rows],xlim=(-.4,3.4),yticks=[14,16,18,20,22],ylim=(13.3,22.3))
    put(f,.015,.927,'覆盖误报次数（共25次）',8.3,ha='left')
    for x0,lab,col,m in [(.122,'关联比例',TEAL,'o'),(.29,'可见比例',RUST,'s')]:
        f.add_artist(Line2D([x0],[.853],transform=f.transFigure,marker=m,color=col,ms=4))
        put(f,x0+.014,.853,lab,7.9,ha='left',color=MUTED)
    b=axis(f,[.619,.34,.343,.463],'x');b.spines[['left','bottom']].set_visible(False)
    for j,(key,col) in enumerate([('扩展版组间差_百分点',TEAL),('两版变化之差_百分点',BLUE)]):
        yy=1-j;vs=np.array([float(r[key]) for r in dates[1:]])
        b.plot([vs.min(),vs.max()],[yy,yy],color=col,lw=1.2)
        for val in np.unique(vs):
            n=int((vs==val).sum())
            offsets=(np.arange(n)-(n-1)/2)*.043
            b.scatter(np.repeat(val,n),yy+offsets,s=10,color=col,alpha=.72,zorder=3)
        b.scatter([float(dates[0][key])],[yy],color=RUST,s=35,marker='D',zorder=4,edgecolor='white',lw=.45)
        b.text((vs.max()+vs.min())/2,yy+.27,f'{vs.min():.2f} 至 {vs.max():.2f}',fontsize=8.2,ha='center')
    b.set(ylim=(-.5,1.49),xlim=(4.5,21),xticks=[5,10,15,20],yticks=[1,0],yticklabels=['扩展版\n组间差','两版变化\n之差'])
    put(f,.59,.927,'逐一剔除23个日期编码',8.3,ha='left')
    f.add_artist(Line2D([.86],[.927],transform=f.transFigure,marker='D',color=RUST,ms=4));put(f,.873,.927,'全量',8,ha='left')
    x_title(a,'回查片段数（段）',8.6)
    x_title(b,'差值（百分点）',8.6)
    caption(f,.248,'a','两种排序的误报回查');caption(f,.75,'b','逐一剔除拍摄日期编码')
    save(f,out,6)

def skeletons(run,out):
    from paired_examples import EDGES, FRAMES
    f=canvas(7);cases=read(run/'审稿修订补算.json')['案例']
    legend(f,[('人物槽位1',BLUE,'o',False),('人物槽位2',RUST,'s',False)],.955)
    rule(f,.5,.128,.5,.87)
    with np.load(run/'work/evaluation.npz') as inp:
        for i,info in enumerate(cases):
            idx,=np.flatnonzero(inp['names'].astype(str)==info['原档']);data=inp['x'][idx]
            left=.018+.505*i; center=left+.23
            put(f,center,.858,f"真实：{info['真实']}     基线：{info['基线']}     扩展：{info['扩展']}",8.6,weight='bold')
            put(f,center,.782,f"有效关联位置  {info['关联位置']} / 32",8.3,color=TEAL)
            visible=data[:,2].astype(bool);mask=np.zeros_like(visible);mask[:,FRAMES]=visible[:,FRAMES]
            xx,yy=data[:,0][mask],data[:,1][mask]
            cx,cy=(xx.min()+xx.max())/2,(yy.min()+yy.max())/2
            span=max(np.ptp(xx),np.ptp(yy),.1)*.61
            for j,idx in enumerate(FRAMES):
                px=left+.014+ .232*(j%2); py=.471-.337*(j//2)
                a=f.add_axes([px,py,.202,.245]);a.set_facecolor('#f2f6f5')
                a.set(xlim=(cx-span,cx+span),ylim=(cy+span,cy-span),aspect='equal',xticks=[],yticks=[])
                for sp in a.spines.values():sp.set_color(GRID);sp.set_linewidth(.6)
                for slot,col in enumerate([BLUE,RUST]):
                    ok=visible[slot,idx]; coords=data[slot,:2,idx]
                    for n1,n2 in EDGES:
                        if ok[n1] and ok[n2]:
                            a.plot(coords[0,[n1,n2]],coords[1,[n1,n2]],color=col,lw=1.12,solid_capstyle='round')
                    a.scatter(coords[0,ok],coords[1,ok],color=col,s=6,marker='os'[slot],zorder=3)
                if not visible[:,idx].any():
                    a.text(.5,.5,'无有效关节',transform=a.transAxes,ha='center',va='center',color=MUTED,fontsize=7.5)
                put(f,px+.101,py-.031,f"采样 {idx+1}  ·  原帧 {info['原帧'][j]}",7.7)
            caption(f,center,'ab'[i],['低比例组新增误报','较高比例组消除误报'][i])
    save(f,out,7)

def confusion(audit,out):
    f=canvas(8);cm=np.array(audit['confusion_counts']);vs=100*cm/cm.sum(1,keepdims=True)
    a=f.add_axes([.15,.11,.81,.737]);cmap=colors.LinearSegmentedColormap.from_list('rates',['#f5f8f7','#bddbd8','#5ca09b','#075a5c'])
    a.imshow(vs,vmin=0,vmax=85,cmap=cmap,aspect='auto')
    for r in range(6):
        for c in range(6):
            a.text(c,r,f'{vs[r,c]:.1f}',ha='center',va='center',fontsize=10,
                   color='white' if vs[r,c]>=50 else INK,weight='bold' if r==c else 'normal')
    a.set(xticks=range(6),xticklabels=LABELS,yticks=range(6),yticklabels=LABELS)
    a.tick_params(top=True,labeltop=True,bottom=False,labelbottom=False,length=0,pad=4,labelsize=9)
    a.set_xticks(np.arange(-.5,6),minor=True);a.set_yticks(np.arange(-.5,6),minor=True)
    a.grid(which='minor',color='white',lw=1.5);a.tick_params(which='minor',length=0)
    for sp in a.spines.values():sp.set_visible(False)
    put(f,.55,.966,'预测动作',9.5,weight='bold')
    put(f,.019,.483,'真实动作',9,rotation=90,weight='bold')
    put(f,.555,.037,'每行以该真实动作的全部判断为分母（%）',8.2,color=MUTED)
    save(f,out,8)

METRICS=[('准确率','accuracy'),('宏F1','macro_f1'),('踢推精确率','precision'),('踢推召回率','recall'),('踢推F1','focus_f1'),('AUC','auc'),('正常误报率','fpr')]

def transfer(inf,out):
    f=canvas(9);m=inf['roles']['external_ntu']['metrics']
    for i,n in enumerate((335,561)):
        left=.012+i*.499
        put(f,left+.008,.946,'指标（%）',8.4,ha='left',color=MUTED)
        for x,label,c in ((.355,'基线',BLUE),(.45,'扩展',TEAL)):
            put(f,left+x+.006,.946,label,8.7,weight='bold',color=c)
            f.add_artist(Line2D([left+x-.026],[.946],transform=f.transFigure,marker='o' if label=='基线' else 'D',
                                markerfacecolor='white' if label=='基线' else c,markeredgecolor=c,ms=4,linestyle='none'))
        rule(f,left,.888,left+.471,.888,GRID)
        for j,(label,k) in enumerate(METRICS):
            y=.812-j*.103
            if j%2==0:box(f,left,y-.047,.471,.094,'#f0f5f4',rounding=0)
            put(f,left+.009,y,label,8.5,ha='left')
            a,b=100*m[str(n)+'_old'][k],100*m[str(n)+'_old_part_time'][k]
            x0=left+.14;w=.147
            rule(f,x0,y,x0+w,y,'#dbe3e3',.65)
            x1,x2=x0+w*a/100,x0+w*b/100
            rule(f,x1,y,x2,y,MUTED,.9)
            f.add_artist(Line2D([x1],[y],transform=f.transFigure,marker='o',mec=BLUE,mfc='white',ms=4,linestyle='none'))
            f.add_artist(Line2D([x2],[y],transform=f.transFigure,marker='D',color=TEAL,ms=3.5,linestyle='none'))
            put(f,left+.355,y,f'{a:.2f}',8.5,color=BLUE);put(f,left+.45,y,f'{b:.2f}',8.5,color=TEAL)
        put(f,left+.14,.121,'0',7.3,color=MUTED);put(f,left+.287,.121,'100',7.3,color=MUTED)
        caption(f,left+.23,'ab'[i],f'{n}段拟合')
    rule(f,.497,.145,.497,.968)
    save(f,out,9)

def recheck(inf,out):
    f=canvas(10);r=inf['roles']['calibration']['push_check']
    missing=r['missed_push'];entered=r['eligible_push'];remain=entered-r['recovered']
    put(f,.024,.921,'初判漏检',9,ha='left',weight='bold')
    put(f,.441,.921,f'{missing}段',11,ha='right',weight='bold')
    left=.027;w=.411
    for j,(v,col,lab,shade) in enumerate([(missing-entered,BLUE,'未进入候选','#eaf1f6'),(remain,RUST,'入选后仍漏检','#f7ece6')]):
        px=left+j*(w/2+.005); ww=w/2-.003
        box(f,px,.37,ww,.375,shade)
        rule(f,px,.747,px+ww,.747,col,2)
        put(f,px+ww/2,.605,str(v)+'段',15,weight='bold',color=col);put(f,px+ww/2,.448,lab,8.4)
    put(f,.235,.224,f"复判找回 {r['recovered']} / {missing} 段",8.8,color=MUTED)
    rule(f,.479,.16,.479,.94)
    put(f,.535,.92,'候选内AUC',9,ha='left',weight='bold')
    put(f,.975,.92,f"{r['eligible_push']}段推人 × {r['eligible_normal']}段正常",8,ha='right',color=MUTED)
    for j,(name,wins,col) in enumerate(zip(['原模型','复判器'],r['rank_wins'],[TEAL,RUST])):
        y=.682-.269*j;v=wins/r['pairs']
        put(f,.535,y,name,8.6,ha='left')
        box(f,.64,y-.029,.211,.058,'#e8efee',rounding=0);box(f,.64,y-.029,.211*v,.058,col,rounding=0)
        put(f,.967,y,f'{v:.3f}',10,ha='right',color=col,weight='bold')
        put(f,.64,y-.088,f"排序正确 {int(wins)}/{r['pairs']} 对",7.8,ha='left',color=MUTED)
    caption(f,.242,'a','8段漏检的复判去向');caption(f,.752,'b','同一批候选上的排序')
    save(f,out,10)

def appendix_a(inf,out):
    f=canvas(11);put(f,.02,.95,'指标值（%）',9,ha='left',weight='bold')
    put(f,.985,.95,'底色比较同组系数4：青色为数值升高，棕色为数值降低',8.2,ha='right',color=MUTED)
    roles=['calibration','evaluation','external_ntu']
    metric_set=[m for m in METRICS if m[1]!='focus_f1']
    for i,role in enumerate(roles):
        record=inf['roles'][role];size=[335,561,561][i];x=.007+i*.332;w=.321
        for j,(lab,k) in enumerate(metric_set):
            y=.74-j*.105
            put(f,x,y,lab,7.8,ha='left')
            base=record['metrics'][f'{size}_old_part_time'][k]
            for z,model in enumerate(['old_part_time','weight','pool']):
                v=record['metrics'][f'{size}_{model}'][k];xx=x+.111+z*.07
                fill='#f0f3f3' if abs(v-base)<5e-7 else ('#d3e8e4' if v>base else '#f3e3d8')
                box(f,xx-.004,y-.044,.068,.089,fill,rounding=.003)
                put(f,xx+.030,y,f'{v*100:.2f}',7.65)
                if j==0:put(f,xx+.03,.86,['系数4','系数16','集成'][z],7.7,weight='bold')
        rule(f,x,.805,x+w,.805,GRID)
        if i<2:rule(f,x+w+.003,.177,x+w+.003,.874)
        caption(f,x+w/2,'abc'[i],['训练侧复核（112段）','航拍测试（212段）','固定机位（120段）'][i])
    save(f,out,11)

def appendix_b(inf,out):
    f=canvas(12);m=inf['roles']['evaluation']['metrics'];limit=m['335_old']['fpr']*100
    a=axis(f,[.099,.225,.855,.656])
    vals=np.array([[100*r['fpr'],100*r['accuracy']] for r in m.values()])
    a.axvspan(0,limit,color='#e4f0eb',zorder=-1);a.axvline(limit,color=TEAL,ls=(0,(3,2)),lw=1)
    for x,y in vals:
        a.scatter(x,y,s=27,facecolor=TEAL if x<=limit+1e-10 else '#8798a2',edgecolor='white',lw=.5,zorder=3)
    best=m['561_pool'];x,y=100*best['fpr'],100*best['accuracy']
    a.scatter([x],[y],s=56,marker='D',color=RUST,edgecolor='white',lw=.55,zorder=5)
    a.annotate(f'561段三种子集成  {y:.2f}%',(x,y),xytext=(30,19),textcoords='offset points',fontsize=8.6,
               color=RUST,weight='bold',arrowprops={'arrowstyle':'-','lw':.8,'color':RUST})
    a.set(xlim=(0,vals[:,0].max()*1.06),ylim=(45,72.5),yticks=[45,50,55,60,65,70],
          ylabel='六类准确率（%）')
    x_title(a,'正常互动误报率（%）',9.0)
    put(f,.107,.944,'29个冻结配置',9,ha='left',weight='bold')
    put(f,.967,.944,'阴影内含边界：误报率 ≤ 25/420',8.3,ha='right',color=TEAL)
    save(f,out,12)

def build(kit,run,out):
    configure();out.mkdir(exist_ok=True,parents=True)
    inf=read(run/'inference_checks.json');audit=read(run/'manuscript_audit.json')
    workflow(out);composition(kit,out);geometry(kit,out);grouped(audit,out);thresholds(audit,out)
    retrieval(run,out);skeletons(run,out);confusion(audit,out);transfer(inf,out);recheck(inf,out)
    appendix_a(inf,out);appendix_b(inf,out)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kit',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--run',type=Path,default=os.environ.get('PAPER_RUN_DIR'))
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.run is None:parser.error('请指定 --run 或设置 PAPER_RUN_DIR')
    import sys
    sys.path.insert(0,str(args.kit/'steps'))
    build(args.kit,args.run,args.out or args.run/'论文插图')

