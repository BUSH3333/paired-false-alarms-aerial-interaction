import argparse
import csv
from pathlib import Path

from specialist import HERE, PREVIOUS, TARGETS, apply, baseline335, evidence, extract, fit, np, old, torch
from evaluate import auc

NAMES=('踢人','推人','拍背','拥抱','递物','握手','未知')
OOF=HERE.parent/'phase_refinement_v1/grouped_run/predictions.npz'


def load(role,rows):
    records=[r for r in rows if r['split']==role]
    with np.load(old.BASE/f'{role}.npz') as src:
        np.testing.assert_array_equal(src['names'],[r['name'] for r in records])
        np.testing.assert_array_equal(src['y'],[r['target'] for r in records])
        batch={k:src[k] for k in ('x','sid','time','y','names')}
    return batch,records


def ceiling(y,pred,allowed,score):
    normal=(y>=2)&allowed
    assert not np.isin(pred[normal],[0,1]).any()
    return float(score[normal].max()) if normal.any() else .5


def stats(y, pred, margin):
    cm=np.bincount(y*7+np.where(pred<0,6,pred),minlength=42).reshape(6,7)
    tp=cm[:,:6].diagonal()
    focus=y<2
    alert=(pred==0)|(pred==1)
    hits=int((focus&alert).sum())
    fp=int((~focus&alert).sum())
    valid=np.isfinite(margin)
    return dict(confusion=cm.tolist(),push_row=cm[1].tolist(),push_hits=int(tp[1]),push_n=int(cm[1].sum()),
                push_recall=float(tp[1]/cm[1].sum()),push_precision=float(tp[1]/max(cm[:,1].sum(),1)),
                normal_false_alerts=fp,normal_n=int((~focus).sum()),normal_fpr=fp/int((~focus).sum()),
                acc=float(tp.sum()/len(y)),macro_f1=float(np.mean(2*tp/np.maximum(cm.sum(1)+cm[:,:6].sum(0),1))),
                focus_precision=hits/max(int(alert.sum()),1),focus_recall=hits/int(focus.sum()),
                focus_f1=2*hits/(int(alert.sum())+int(focus.sum())),margin_auc=auc(focus[valid],margin[valid]),
                correct=int(tp.sum()))


def paired_ci(y,people,delta,mask):
    _,ix=np.unique(people,return_inverse=True)
    n=int(ix.max()+1)
    weights=np.random.default_rng(20261118).multinomial(n,np.full(n,1/n),5000)
    den=weights@np.bincount(ix,weights=mask,minlength=n)
    num=weights@np.bincount(ix,weights=delta*mask,minlength=n)
    return np.quantile(num[den>0]/den[den>0],[.025,.975]).tolist()


def save_role(out,role,batch,records,p,valid,support,score,cut):
    y=batch['y']
    base,new,allowed,bm,nm=apply(p,valid,support,score,cut)
    change=base!=new
    assert np.all((new[change]==1)&np.isin(base[change],TARGETS))
    assert np.array_equal(base[~valid],new[~valid])
    before,after=stats(y,base,bm),stats(y,new,nm)
    recovered=int(np.sum(change&(y==1)))
    added=int(np.sum(change&(y>=2)))
    assert after['push_hits']-before['push_hits']==recovered
    assert after['normal_false_alerts']-before['normal_false_alerts']==added
    people=[r['person'] for r in records]
    by_class={name:dict(n=int(np.sum(y==i)),changed=int(np.sum(change&(y==i))),
                        before=int(np.sum((y==i)&(base==1))),after=int(np.sum((y==i)&(new==1))))
              for i,name in enumerate(NAMES[:6])}
    s=dict(n=len(y),cut=cut,before=before,after=after,recovered=recovered,new_false_alerts=added,
           valid=int(valid.sum()), supported=int(support.sum()),eligible=int(allowed.sum()),
           eligible_true_push=int((allowed&(y==1)).sum()),eligible_normal=int((allowed&(y>=2)).sum()),
           per_true_class=by_class,push_delta_ci=paired_ci(y,people,change,y==1),
           fpr_delta_ci=paired_ci(y,people,change,y>=2))
    old.write(out/(role+'.json'),s)
    with (out/(role+'_片段明细.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['片段','主参与者','日期','真值','原输出','复判输出','支持时序','进入复判','复判分数','冻结阈值','改变'])
        for i,r in enumerate(records):
            writer.writerow([r['name'],r['person'],r['day'],NAMES[y[i]],NAMES[base[i]],NAMES[new[i]],
                             int(support[i]),int(allowed[i]),format(score[i],'.12g'),format(cut,'.12g'),int(change[i])])
    return s


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    manifests=old.read(old.BASE/'manifest.json')
    roles=('fit','selection','calibration')
    sets=[[r for r in manifests if r['split']==role] for role in roles]
    for i,a in enumerate(sets):
        for b in sets[i+1:]:
            for k in ('person','day','name','sha256'):
                assert {r[k] for r in a}.isdisjoint(r[k] for r in b)
    inputs=[HERE/'study.py',HERE/'specialist.py',OOF,old.BASE/'manifest.json',PREVIOUS/'run/model335.npz',
            old.OLD/'runs/joint_id_17/best.pt',PREVIOUS/'run.py',PREVIOUS/'features.py',
            old.OLD/'geometry.py',old.OLD/'experiment.py',old.BASE/'train.py',old.BASE/'evaluate.py']
    protocol=dict(created=old.timestamp(),targets=list(TARGETS),base='default seed 17; 335 OOF for diagnosis, frozen 335 fit for 114 and 112',
        specialist='Push vs all other classes, equally weighted positive/negative totals, =.05 ridge in equal mean of motion-response and old geometry RBF kernels. Frames standardised within clips. 2/4-step lags use same nonnegative local association segment and advancing frame time. Require at least three supported short windows.',
        trigger='Only from pat_back, hug, give_object to push; strict > threshold. Kicks, existing pushes, handshakes and unknown outputs preserved.',
        choice='Six groups with held-out main persons and dates on 335. Maximum of .5 and every eligible normal OOF score, strict >. Refit on supported 335. Ceiling can only increase using eligible normal scores in 114; no parameter selection using 112.',
        gate='Locked comparison on 112: at least one newly correctly detected push and zero extra false alerts on normal clips. One run. No test/NTU scoring or automatic deployment.',
        audit='Previous rounds have seen all three training-side roles. Subject bootstrap 5000 is descriptive. Midpoints, class labels and raw decisions are clip-level. Secondary attention AUC uses signed maximum-class margin, not the historical sum-of-probabilities AUC.',
        files={str(f.relative_to(HERE.parent)):old.sha(f) for f in inputs})
    old.write(out/'protocol.json',protocol)
    b,rows=load('fit',manifests)
    with np.load(OOF) as data:
        np.testing.assert_array_equal(data['names'],b['names'])
        np.testing.assert_array_equal(data['y'],b['y'])
        groups=np.array([r['group'] for r in rows])
        np.testing.assert_array_equal(groups,data['groups'])
        p=data['single'][0]
        old.write(out/'diagnosis.json',{key:np.bincount(a[b['y']==1].argmax(1),minlength=6).tolist()
                for key,a in [('default',p),('ensemble',data['ensemble'])]})
    features,good=extract(b)
    valid=b['x'][:,:,2].any((1,2,3))
    scores=np.full(len(rows),np.nan)
    for g in np.unique(groups):
        val=groups==g
        for key in ('person','day'):
            assert {r[key] for r,v in zip(rows,val) if v}.isdisjoint(r[key] for r,v in zip(rows,val) if not v)
        m=fit(features,b['y'],good&~val)
        scores[val]=evidence({k:v[val] for k,v in features.items()},m)
    assert np.isfinite(scores).all()
    base,_,allowed,_,_=apply(p,valid,good,scores,.5)
    cut0=max(.5,ceiling(b['y'],base,allowed,scores))
    save_role(out,'fit_oof',b,rows,p,valid,good,scores,cut0)
    model=fit(features,b['y'],good)
    np.savez_compressed(out/'specialist335.npz',**model)
    for role in roles[1:]:
        batch,rows=load(role,manifests)
        p,valid=baseline335(batch)
        observed=np.where(valid,p.argmax(1),-1)
        ref=HERE.parent/'phase_refinement_v1/run'/f'{role}_335.npz'
        with np.load(ref) as d:
            np.testing.assert_array_equal(d['names'],batch['names'])
            np.testing.assert_array_equal(d['baseline_pred'][0],observed)
        features,good=extract(batch)
        scores=evidence(features,model)
        if role=='selection':
            _,_,allowed,_,_=apply(p,valid,good,scores,cut0)
            cut=max(cut0,ceiling(batch['y'],observed,allowed,scores))
            freeze=dict(created=old.timestamp(),oof_cut=cut0,threshold=cut,protocol=old.sha(out/'protocol.json'),
                        model=old.sha(out/'specialist335.npz'),targets=list(TARGETS))
            old.write(out/'freeze.json',freeze)
        else:
            lock=old.read(out/'freeze.json')
            assert lock['model']==old.sha(out/'specialist335.npz') and lock['protocol']==old.sha(out/'protocol.json')
            cut=lock['threshold']
        s=save_role(out,role,batch,rows,p,valid,good,scores,cut)
        print(role,s['before']['push_row'],s['after']['push_row'],s['new_false_alerts'],flush=True)
    old.write(out/'decision.json',dict(created=old.timestamp(),passed=s['recovered']>0 and s['new_false_alerts']==0,
                                      recovered=s['recovered'],new_false_alerts=s['new_false_alerts']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=HERE/'run')
    main(parser.parse_args().out)
