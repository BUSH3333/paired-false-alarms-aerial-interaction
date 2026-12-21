import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from models import ARMS,augment,create

OUT=Path(__file__).resolve().parent
SEEDS=[17,42,2026]


def load(role):
    with np.load(OUT/(role+'.npz')) as f:
        return {k:torch.tensor(f[k]) for k in ['x','sid','time','y']}


def metrics(y,p):
    y=np.asarray(y);pred=np.asarray(p).argmax(1)
    cm=np.zeros((6,6),int)
    np.add.at(cm,(y,pred),1)
    precision=np.diag(cm)/np.maximum(cm.sum(0),1)
    recall=np.diag(cm)/np.maximum(cm.sum(1),1)
    f1=2*precision*recall/np.maximum(precision+recall,1e-12)
    return dict(acc=float((pred==y).mean()),macro_f1=float(f1.mean()),confusion=cm.tolist(),precision=precision.tolist(),recall=recall.tolist(),f1=f1.tolist())


@torch.no_grad()
def predict(model,data):
    model.eval();parts=[]
    for start in range(0,len(data['y']),16):
        idx=slice(start,start+16)
        parts.append(model(data['x'][idx],data['sid'][idx],data['time'][idx]).softmax(1))
    return torch.cat(parts).numpy()


def run(arm,seed,epochs):
    directory=OUT/'runs'/f'{arm}_{seed}';directory.mkdir(parents=True,exist_ok=True)
    if (directory/'DONE.json').exists():
        return
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    fit=load('fit');selection=load('selection')
    model=create(arm);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.00001)
    params=sum(p.numel() for p in model.parameters());best=-1.;start=time.perf_counter();history=[]
    protocol_hash=hashlib.sha256((OUT/'PROTOCOL.json').read_bytes()).hexdigest()
    for epoch in range(epochs):
        model.train();order=torch.randperm(len(fit['y']),generator=torch.Generator().manual_seed(seed*10000+epoch))
        augrng=torch.Generator().manual_seed(seed*10000+epoch+30000000)
        total=0.;epstart=time.perf_counter()
        for ids in order.split(16):
            x=fit['x'][ids]
            if arm!='lite_plain':x=augment(x,augrng)
            optimizer.zero_grad(set_to_none=True)
            logits=model(x,fit['sid'][ids],fit['time'][ids])
            loss=torch.nn.functional.cross_entropy(logits,fit['y'][ids])
            assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
            total+=loss.item()*len(ids)
        scheduler.step();p=predict(model,selection);m=metrics(selection['y'],p)
        row=dict(epoch=epoch+1,train_loss=total/len(order),selection_acc=m['acc'],selection_macro_f1=m['macro_f1'],seconds=time.perf_counter()-epstart)
        history.append(row)
        if m['macro_f1']>best:
            best=m['macro_f1'];best_epoch=epoch+1
            torch.save(dict(state_dict=model.state_dict(),arm=arm,seed=seed,epoch=best_epoch,protocol_sha256=protocol_hash),directory/'best.pt')
        (directory/'history.json').write_text(json.dumps(history,indent=2))
        print(json.dumps(dict(arm=arm,seed=seed,**row)),flush=True)
    model.load_state_dict(torch.load(directory/'best.pt',weights_only=True)['state_dict'])
    for role in ['selection','calibration']:
        d=load(role);np.savez_compressed(directory/(role+'_predictions.npz'),y=d['y'].numpy(),p=predict(model,d))
    summary=dict(arm=arm,seed=seed,epochs=epochs,best_epoch=best_epoch,selection_macro_f1=best,parameters=params,seconds=time.perf_counter()-start,protocol_sha256=protocol_hash)
    (directory/'DONE.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--arms',nargs='+',default=ARMS);parser.add_argument('--seeds',nargs='+',type=int,default=SEEDS);parser.add_argument('--epochs',type=int,default=30);parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args();torch.set_num_threads(args.threads)
    protocol=json.loads((OUT/'PROTOCOL.json').read_text())
    assert args.epochs==protocol['epochs'] and args.threads==protocol['threads']
    for arm in args.arms:
        assert arm in ARMS
        for seed in args.seeds:run(arm,seed,args.epochs)
