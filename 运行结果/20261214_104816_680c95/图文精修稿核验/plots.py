"""Regenerate the quantitative figures from the December full run; no training required."""
from pathlib import Path
import sys,csv,os,json
from collections import Counter
import numpy as np
from tempfile import TemporaryDirectory
os.environ.setdefault('MPLCONFIGDIR',str(Path(sys.argv[3])/'mpl'))
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager,colors
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
kit=Path(sys.argv[1])/'论文数据复现包'
run=Path(sys.argv[2]);dest=Path(sys.argv[3]);out=dest/'统计图'
out.mkdir(exist_ok=True)
for n in ['msyh.ttc','msyhbd.ttc']:
    font_manager.fontManager.addfont('C:/Windows/Fonts/'+n)
ink='#173344';gray='#455D6C';grid='#D5E1E6';blue='#315C89';teal='#007B73';rust='#B75029';purple='#67558A'
pale='#F0F6F8';mint='#E6F4F1';tint='#FDECE1'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'mathtext.fontset':'stix','font.size':10,'text.color':ink,
    'xtick.color':gray,'ytick.color':gray,'axes.labelcolor':ink,'axes.edgecolor':'#98AFBA','axes.linewidth':.75,'axes.unicode_minus':True,
    'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,'svg.fonttype':'path','svg.hashsalt':'uav-dec14','pdf.fonttype':42})
def load(f):return json.loads(f.read_text('utf-8-sig'))
def csvload(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
summary=load(run/'inference_checks.json')['roles']
audit=load(run/'manuscript_audit.json')
metrics=[('准确率','accuracy'),('宏平均'+r'$\mathrm{F}_{1}$','macro_f1'),('踢推精确率','precision'),('踢推召回率','recall'),('踢推'+r'$\mathrm{F}_{1}$','focus_f1'),('AUC','auc'),('正常误报率','fpr')]
def start(h):
    global f
    f=plt.figure(figsize=(7.5,h),facecolor='white')
def tx(x,y,t,sz=9.6,col=ink,wt=False,ha='center',**kw):
    return f.text(x,y,t,fontsize=sz,ha=ha,va='center',color=col,fontweight='bold' if wt else 'normal',**kw)
def line(x1,y1,x2,y2,col=grid,lw=.8):
    f.add_artist(Line2D([x1,x2],[y1,y2],lw=lw,c=col,transform=f.transFigure))
def rect(x,y,w,h,col):
    f.add_artist(Rectangle((x,y),w,h,facecolor=col,edgecolor='none',transform=f.transFigure,zorder=-2))
def badge(x,y,c,t,sz=9.5):
    line(x,y,x+.019,y,c,5.3);tx(x+.034,y,t,sz,ink,False,'left')
def cap(x,letter,t,y=.05):tx(x,y,'（'+letter+'）'+t,10.7,ink,True)
def ax(pos,dim='y'):
    a=f.add_axes(pos);a.spines[['top','right','left']].set_visible(False)
    if dim:a.grid(axis=dim,color=grid,lw=.66)
    a.tick_params(pad=5,labelsize=9.0);return a
def finish(n,title):
    stem=('图'+str(n) if type(n)==int else '附图'+n)+'_'+title
    f.savefig(out/(stem+'.svg'),metadata={'Date':None})
    f.savefig(out/(stem+'.png'),dpi=360)
    f.savefig(dest/f'check{n}.png',dpi=128)
    plt.close(f)
def xt(a,title):a.set_xlabel(title,fontsize=9.1,labelpad=6,loc='right',color=gray)
def top(x,y,txt):tx(x,y,txt,10.1,ink,True,'left')
def draw2():
    start(3.02)
    rows=load(kit/'assets/core_validation_v1/manifest.json')
    ntu=load(kit/'assets/core_validation_v1/external_manifest.json')
    train=[q for q in rows if q['official']=='train'];test=[q for q in rows if q['official']!='train']
    def counts(data):return [sum(v['target']>=2 for v in data),sum(v['target']<2 for v in data)]
    groups=[('UAV-Human',['拟合组','开发组','复核组'],[sum(v['split']==q for v in train) for q in ['fit','selection','calibration']],[blue,teal,'#D28A46'],'航拍训练侧'),
           ('UAV-Human',['正常互动','踢人或推人'],counts(test),[teal,'#C46A3E'],'航拍测试侧'),('NTU RGB+D',['正常互动','踢人或推人'],counts(ntu),[teal,'#C46A3E'],'固定机位对照')]
    for j,(title,labels,vals,cs,caption) in enumerate(groups):
        x=.16667+j/3
        tx(x,.944,title,10.7,ink,True)
        a=f.add_axes([x-.115,.405,.23,.51])
        a.pie(vals,startangle=90,counterclock=False,colors=cs,wedgeprops={'width':.27,'linewidth':1.7,'edgecolor':'white'},radius=1.16)
        a.text(0,.095,str(sum(vals)),ha='center',va='center',size=18.4,weight='bold',color=ink)
        a.text(0,-.40,'段',ha='center',va='center',size=9,color=gray)
        for l,(name,n,c) in enumerate(zip(labels,vals,cs)):
            yy=.338-l*.094
            badge(x-.14,yy,c,name,9.2)
            tx(x+.139,yy,f'{n}  ({n/sum(vals):.1%})',9.0,gray,False,'right')
        cap(x,'abc'[j],caption,.045)
        if j<2:line((j+1)/3,.125,(j+1)/3,.96)
    finish(2,'样本构成')
def draw3():
    start(2.47)
    with np.load(next((run/'work').glob('fit_*/oof_predictions.npz'))) as ar:
        y=ar['y'];groups=ar['groups'];arm=['old','part','old_part','old_part_time']
        def macro(key,sel):
            c=np.bincount(6*y[sel]+ar[key][sel].argmax(1),minlength=36).reshape(6,6)
            return (200*np.diag(c)/np.maximum(1,c.sum(0)+c.sum(1))).mean()
        idx,ns=np.unique(groups,return_counts=True)
        v=np.array([[macro(k,m) for k in arm] for m in [y>=0,groups!=idx[ns.argmax()]]])
    assert np.allclose(v[:,2:].round(2),[[80.51,82.41],[76.79,76.75]])
    a=ax([.276,.285,.462,.607],'x');a.set_ylim(-.53,3.53)
    y=np.arange(3,-1,-1)
    a.axhspan(-.47,.47,color=mint,zorder=-1)
    for p,(u,t) in zip(y,v.T):
        a.plot([u,t],[p,p],color='#A6BCC5',lw=2.2,solid_capstyle='round')
        a.scatter(t,p,s=53,facecolors='white',edgecolor=rust,lw=1.6,zorder=4)
        a.scatter(u,p,s=32,c=teal,marker='D',zorder=5)
    a.set(xlim=(67,84),xticks=[68,70,72,74,76,78,80,82,84],yticks=y,yticklabels=['原几何','仅部位几何','原几何＋部位几何','原几何＋部位几何＋时序'])
    xt(a,'折外宏平均'+r'$\mathrm{F}_{1}$'+'（%）')
    for j,(t,c) in enumerate([('全部335段',teal),('去掉最大折后144段',rust)]):
        x=[.795,.931][j]
        tx(x,.943,['335段','144段'][j],9.7,c,True)
        for k,num in enumerate(v[j]):tx(x,.285+.607*(3-k+.53)/4.06,f'{num:.2f}',10,c,k==3)
    tx(.016,.943,'几何表示',9.7,ink,True,'left')
    for x,marker,color,t in [(.272,'D',teal,'全部6折'),(.488,'o',rust,'去掉最大折')]:
        f.add_artist(Line2D([x],[.941],marker=marker,ls='none',color=color,mfc='white' if marker=='o' else color,ms=5.7))
        tx(x+.019,.943,t,9.4,ink,False,'left')
    finish(3,'几何表示及最大折敏感性')
def draw4():
    start(3.04)
    data=audit['strata']['335_old_0.5']
    badge(.25,.946,blue,'基线版（335段拟合）',9.7);badge(.544,.946,teal,'扩展版（561段拟合）',9.7)
    for i,(key,mx,ticks,lab) in enumerate([('FP',24,[0,5,10,15,20],'正常互动误报率'),('TP',96,[0,20,40,60,80],'踢推召回率')]):
        a=ax([.075+.5*i,.285,.401,.50]);a.set(xlim=(-.56,1.56),ylim=(0,mx),yticks=ticks)
        rows=[data['low_'+key],data['high_'+key]]
        for j,(nm,col) in enumerate([('a',blue),('b',teal)]):
            v=np.array([sum(row[nm])*100/(row['n']*3) for row in rows]);xx=np.array([0,1])+(j-.5)*.348
            a.bar(xx,v,width=.316,color=col)
            for x,z in zip(xx,v):a.text(x,z+.035*mx,f'{z:.2f}',ha='center',va='bottom',size=9.6,weight='bold',color=col)
        a.set_xticks([0,1],[f"{g}组（{v['n']}段）" for v,g in zip(rows,['低比例','较高比例'])])
        top(.023+.50*i,.846,lab+'（%）')
        xt(a,'关联分组')
        cap(.25+.5*i,'ab'[i],['正常互动','踢人与推人'][i])
    line(.5,.15,.5,.85)
    finish(4,'分组误报率与召回率')
def draw5():
    start(3.36)
    ds=[audit['strata']['335_old_'+str(c)] for c in (.4,.5,.6)]
    tx(.012,.953,'误报率变化（百分点）',10.2,ink,True,'left')
    tx(.985,.953,'竖线为95%描述性区间，底色标示主分界',9,gray,False,'right')
    for j,(key,col,tit) in enumerate([('low_FP',blue,'低比例组'),('high_FP',rust,'较高比例组'),('FP_interaction',teal,'两组变化之差')]):
        a=ax([.066+.329*j,.31,.263,.563]);a.spines['bottom'].set_visible(False)
        a.axvspan(.61,1.39,fc='#EAF2F4',zorder=0);a.axhline(0,c='#536978',lw=1.05)
        vals=np.array([d[key].get('diff_points',d[key].get('points')) for d in ds]);lo,hi=np.array([d[key]['ci_points'] for d in ds]).T
        xx=np.arange(3)
        if j==2:a.plot(xx,vals,color=col,lw=1.8,zorder=2)
        a.errorbar(xx,vals,[vals-lo,hi-vals],fmt=['o','s','D'][j],color=col,mec='white',mew=1.1,lw=1.6,ms=6.5,capsize=4,zorder=3)
        for x,v in enumerate(vals):
            yy=hi[x]+1.9 if j!=1 else lo[x]-1.95
            a.text(x,yy,f'{v:+.2f}',ha='center',va='center',color=col,size=9.0,weight='bold')
        a.set(xlim=(-.46,2.46),ylim=(-10,18.4),yticks=[-5,0,5,10,15],xticks=range(3),xticklabels=[f"{t:.1f}\n{d['low_FP']['n']}/{d['high_FP']['n']}" for t,d in zip([.4,.5,.6],ds)])
        a.tick_params(pad=1.5,labelsize=8.7)
        xt(a,'分界值及两组段数')
        cap(.175+.328*j,'abc'[j],tit)
    finish(5,'分界敏感性与变化差')
def draw6():
    start(3.33)
    rows=csvload(run/'图6_回查.csv');dates=csvload(run/'图6_日期.csv')
    a=ax([.062,.275,.402,.515]);xx=np.arange(4)
    a.set(xlim=(-.53,3.53),ylim=(0,25),yticks=np.arange(0,26,5),xticks=xx,xticklabels=[row['回查段数'] for row in rows])
    top(.01,.951,'覆盖的误报（共25次）');badge(.054,.857,teal,'关联比例',8.9);badge(.268,.857,rust,'可见比例',8.9)
    for i,(nm,c) in enumerate([('关联',teal),('可见',rust)]):
        lo=np.array([int(u[nm+'最少']) for u in rows]);hi=np.array([int(u[nm+'最多']) for u in rows]);xs=xx+(i-.5)*.35
        a.bar(xs,lo,width=.315,color=c)
        for j,(x,v,w) in enumerate(zip(xs,lo,hi)):
            if w!=v:a.bar(x,w-v,.315,bottom=v,fc='#A9D8D1',ec=c,lw=.55,hatch='///')
            if i==0 and v==w:a.text(j,w+.85,str(v),ha='center',va='bottom',size=9.8,weight='bold',color=ink)
    a.text(-.28,17.1,'15–16',ha='center',size=8.65,color=teal,weight='bold');a.text(.25,19.15,'17',ha='center',size=9,color=rust,weight='bold')
    xt(a,'回查片段数（段）');cap(.236,'a','等量回查覆盖的误报')
    line(.489,.144,.489,.97)
    top(.509,.951,'逐一剔除23个日期编码')
    badge(.533,.857,blue,'扩展版组间差',8.55);badge(.777,.857,teal,'变化之差',8.55)
    a=ax([.564,.275,.407,.515]);xx=np.arange(23)
    for j,(name,col) in enumerate([('扩展版组间差_百分点',blue),('两版变化之差_百分点',teal)]):
        vals=np.array([float(row[name]) for row in dates[1:]]);full=float(dates[0][name])
        a.axhline(full,color=col,alpha=.55,ls=(0,(3,3)),lw=1.05)
        a.plot(xx,vals,c=col,marker='o' if j==0 else 's',lw=1.3,ms=3.2,mew=.45,mec='white')
        ij=np.argmin(vals) if j==0 else np.argmax(vals)
        if j==0:
            a.annotate('剔除0911后 9.52',xy=(ij,vals[ij]),xytext=(13.25,12.7),ha='center',va='center',fontsize=8.6,color=blue,arrowprops={'arrowstyle':'-','lw':.8,'color':blue})
    ticks=[0,4,8,12,17,22]
    a.set(xticks=ticks,xticklabels=[dates[t+1]['剔除日期'] for t in ticks],xlim=(-.65,22.75),ylim=(0,23),yticks=[0,5,10,15,20])
    a.tick_params(axis='x',labelsize=7.95)
    xt(a,'剔除的日期编码（月日）')
    tx(.565,.758,'百分点',8.2,gray,False,'left')
    cap(.75,'b','分组差异对日期构成的敏感性')
    finish(6,'等量回查与日期敏感性')


def draw8():
    start(3.83)
    counts=np.array(audit['confusion_counts']);v=100*counts/counts.sum(axis=1,keepdims=True)
    names=['踢人','推人','拍背','拥抱','递物','握手']
    a=f.add_axes([.174,.076,.811,.736])
    a.set_xlim(0,6);a.set_ylim(6,0);a.set_axis_off()
    cmap=colors.LinearSegmentedColormap.from_list('scores',['#F3F7F9','#CADFE7','#6399AF','#1F5B78','#113F59'])
    for j in range(6):
        a.text(j+.5,-.33,names[j],size=10.1,color=ink,ha='center',va='center',weight='bold')
        a.text(-.16,j+.5,names[j]+'  '+str(counts[j].sum())+'次',size=9.5,color=ink,ha='right',va='center')
        for h in range(6):
            value=v[j,h];col=cmap(value/88)
            if j>=2 and h<2:col=colors.to_rgba('#F7DCCB' if counts[j,h] else '#FBF3EF')
            a.add_patch(Rectangle((h+.01,j+.018),.98,.964,fc=col,ec='white',lw=.7))
            fg='white' if value>49 else rust if j>=2 and h<2 else ink
            a.text(h+.5,j+.5,f'{value:.1f}%',size=10.1,color=fg,weight='bold' if j==h or (j>=2 and h<2 and counts[j,h]) else 'normal',ha='center',va='center')
    a.plot([2,2],[0,6],color='white',lw=2.5);a.plot([0,6],[2,2],color='white',lw=2.5)
    tx(.008,.942,'真实动作',10.3,ink,True,'left')
    for x,w,t,c,tc in [(.174,.27,'预测为踢推',tint,rust),(.446,.539,'预测为正常互动',mint,teal)]:
        rect(x,.897,w,.084,c);tx(x+w/2,.94,t,10,tc,True)
    tx(.5,.028,'行内百分比按三个种子的判断次数计算，浅橙色区域为正常互动误报。',8.8,gray)
    finish(8,'六类动作混淆矩阵')
def draw9():
    start(3.67)
    m=summary['external_ntu']['metrics']
    for j in range(7):
        y=.785-j*.095
        if j%2==0:rect(.004,y-.044,.99,.088,pale)
        tx(.011,y,metrics[j][0],9.7,ink,False,'left')
    tx(.011,.90,'指标（%）',9.4,ink,True,'left')
    for i,n in enumerate((335,561)):
        l=.173+i*.411
        for dx,t,c in [(.042,'基线',blue),(.136,'扩展',teal),(.288,'差值（百分点）',gray)]:tx(l+dx,.9,t,9.3,c,True)
        vals=[(100*m[f'{n}_old'][key],100*m[f'{n}_old_part_time'][key]) for _,key in metrics]
        center=l+.295
        line(center,.163,center,.83,'#8196A1',.8)
        for j,(old,new) in enumerate(vals):
            y=.785-j*.095;delta=new-old
            tx(l+.042,y,f'{old:.2f}',9.2,blue)
            tx(l+.136,y,f'{new:.2f}',9.2,teal)
            edge=center+delta*.0095
            col=blue if delta<0 else teal
            rect(min(center,edge),y-.012,max(abs(edge-center),.0009),.024,col)
            tx(center+(.012 if delta<0 else -.012),y,f'{delta:+.2f}',8.65,ink,False,'left' if delta<0 else 'right')
        cap(l+.191,'ab'[i],str(n)+'段拟合',.05)
    line(.004,.851,.994,.851,'#7B9BAA',1);line(.58,.132,.58,.95)
    tx(.015,.127,'差值取扩展版减基线版。正常误报率升高表示误报增多。',8.5,gray,False,'left')
    finish(9,'固定机位同规模比较')
def draw10():
    start(2.77);p=summary['calibration']['push_check']
    miss=p['missed_push'];yes=p['eligible_push'];no=miss-yes;recover=p['recovered'];total=p['pairs']
    top(.015,.922,f'{miss} 段推人初判漏检')
    for j,(n,c,t) in enumerate([(no,blue,'有效窗口不足'),(yes,rust,'未超过改判阈值')]):
        y=.695-j*.235
        for m in range(n):
            f.add_artist(Line2D([.044+m*.038],[y],marker='o',mec=c,mfc=c,ms=9,ls='none'))
        tx(.199,y,f'{n}段',10.7,c,True,'left');tx(.274,y,t,9.2,ink,False,'left')
    rect(.018,.168,.42,.147,mint);tx(.228,.243,f'复判找回 {recover} 段',10.8,teal,True)
    line(.467,.14,.467,.965)
    top(.493,.92,'同一批候选的排序');tx(.991,.919,'4 段推人 × 46 段正常互动',9.0,gray,False,'right')
    for j,(name,wins) in enumerate(zip(['原模型','复判器'],p['rank_wins'])):
        y=.725-j*.324;val=wins/total
        tx(.493,y,name,9.7,ink,True,'left')
        tx(.99,y,f'AUC  {val:.3f}',10.4,blue,True,'right')
        rect(.494,y-.158,.494,.093,'#DCE5EA');rect(.494,y-.158,.494*val,.093,blue)
        tx(.494,y-.225,f'排对 {int(wins)} 对',8.8,blue,False,'left');tx(.991,y-.225,f'排错 {int(total-wins)} 对',8.8,gray,False,'right')
    cap(.22,'a','候选筛选与改判结果');cap(.737,'b','184对得分的排序')
    finish(10,'推人漏检的复判结果')
def drawA():
    start(3.65)
    ms=[m for m in metrics if m[1]!='focus_f1']
    for j,(title,key) in enumerate(ms):
        tx(.012,.741-.103*j,title,9.4,ink,False,'left')
    tx(.012,.873,'指标（%）',9.4,ink,True,'left')
    for i,(role,n,capname) in enumerate([('calibration',335,'训练侧112段'),('evaluation',561,'航拍212段'),('external_ntu',561,'固定机位120段')]):
        body=summary[role]['metrics'];x=.163+i*.279
        for j,(title,key) in enumerate(ms):
            baseline=body[f'{n}_old_part_time'][key]
            for m,model in enumerate(['old_part_time','weight','pool']):
                val=body[f'{n}_{model}'][key];left=x+.088*m
                clr='#EDF2F5' if abs(val-baseline)<5e-7 else ('#D5ECE7' if val>baseline else '#F8E5D9')
                rect(left,.741-.103*j-.048,.085,.096,clr)
                tx(left+.0425,.741-.103*j,f'{val*100:.2f}',9.05,ink)
                if j==0:tx(left+.0425,.875,['系数4','系数16','集成'][m],9.0,ink,True)
        cap(x+.13,'abc'[i],capname,.088)
    line(.01,.814,.999,.814)
    tx(.01,.968,'与同组系数4比较',9.3,ink,True,'left')
    for x,t,col in [(.42,'数值升高','#D5ECE7'),(.62,'数值降低','#F8E5D9'),(.824,'数值相同','#EDF2F5')]:
        rect(x,.946,.03,.048,col);tx(x+.041,.969,t,8.8,ink,False,'left')
    finish('A','融合系数与集成')
def drawB():
    start(3.46);data=summary['evaluation']['metrics'];limit=100*data['335_old']['fpr']
    a=ax([.098,.22,.875,.648],'both')
    a.axvspan(0,limit,fc=mint,zorder=0);a.axvline(limit,color=teal,ls=(0,(4,3)),lw=1.5)
    for key,row in data.items():
        x,y=row['fpr']*100,row['accuracy']*100
        if key in ('561_pool','561_weight','335_old'):continue
        a.scatter(x,y,s=31,edgecolor=teal if x<=limit+1e-8 else '#78909F',facecolor=teal if x<=limit+1e-8 else 'white',lw=1.1,zorder=3)
    for key,t,col,offset in [('561_pool','三种子集成   66.51%',teal,(-63,14)),('561_weight','系数16   68.71%',rust,(14,2)),('335_old','基线   62.11%',blue,(25,-17))]:
        row=data[key];x,y=100*row['fpr'],100*row['accuracy']
        a.scatter(x,y,marker='D',s=53,color=col,edgecolor='white',lw=.9,zorder=4)
        a.annotate(t,(x,y),offset,textcoords='offset points',va='center',fontsize=9.3,weight='bold',color=col,arrowprops={'arrowstyle':'-','lw':.9,'color':col},bbox=dict(fc='white',ec='none',alpha=.87,pad=1))
    a.set(xlim=(0,20),ylim=(44,73.5),yticks=[45,50,55,60,65,70],xticks=np.arange(0,21,2))
    xt(a,'正常互动误报率（%）')
    top(.012,.943,'六类准确率（%）');tx(.977,.943,'绿色区域为预算内范围，虚线对应25/420',9.25,gray,False,'right')
    finish('B','候选配置与误报预算')
if __name__=='__main__':
    for func in [draw2,draw3,draw4,draw5,draw6,draw8,draw9,draw10,drawA,drawB]:func()

