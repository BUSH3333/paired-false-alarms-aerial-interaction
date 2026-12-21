"""Draw the two panels of Figure 6 from recomputed counts and date deletions."""
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def draw(path, budgets, dates):
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':'sans-serif',
        'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
        'axes.unicode_minus':False,'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#a9b7bc','xtick.major.size':0,'ytick.major.size':0})
    fig, (left,right) = plt.subplots(1,2,figsize=(7.1,2.55),gridspec_kw={'width_ratios':[1,1.28]})
    xs = np.arange(len(budgets))
    for start,offset,color,symbol,label in [(1,-.095,'#126963','o','有效关联帧比例'),
                                              (3,.095,'#ab552e','s','关节可见比例')]:
        low,high = np.array([row[start:start+2] for row in budgets]).T
        left.errorbar(xs+offset,(low+high)/2,yerr=(high-low)/2,fmt=symbol,capsize=3,
                      markersize=4,linewidth=1,color=color,label=label)
    left.set(xticks=xs,xticklabels=[r[0] for r in budgets],ylim=(13,22.5),yticks=(14,16,18,20,22),
             xlim=(-.42,3.42),ylabel='覆盖误报次数（共25次）',xlabel='（a）从212段中回查的片段数')
    left.legend(loc='lower right',frameon=False,fontsize=7)
    for y,col in [(1,1),(0,2)]:
        values = sorted(row[col] for row in dates[1:])
        right.hlines(y,values[0],values[-1],color='#9dabae',linewidth=2)
        ties = Counter()
        for value in values:
            key = round(value,1)
            n = ties[key]
            ties[key] += 1
            offset = ((n+1)//2) * (1 if n%2 else -1) * .04
            right.plot(value,y+offset,'o',ms=2.5,color='#126963',alpha=.7)
        right.plot(dates[0][col],y,'D',ms=4,color='#ab552e')
        right.text(np.mean(values),y+.27,f'{values[0]:.2f} 至 {values[-1]:.2f}',ha='center',fontsize=7.6)
    right.set(yticks=(0,1),yticklabels=('两版变化之差','扩展版组间差'),xlim=(4,22),
              ylim=(-.4,1.56),xticks=(5,10,15,20),xlabel='（b）逐一剔除日期后的差值（百分点）')
    for axis in (left,right):
        axis.grid(axis='y',linewidth=.5,alpha=.22)
        axis.set_axisbelow(True)
    fig.subplots_adjust(left=.095,right=.99,bottom=.24,top=.90,wspace=.49)
    fig.savefig(path,dpi=320,facecolor='white')
    plt.close(fig)

