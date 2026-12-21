"""A restricted second look at pat-back, hug and object-transfer predictions."""
from pathlib import Path
import sys
import warnings

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'interaction_temporal_v1'
sys.path.insert(0, str(PREVIOUS))
import run as old
from experiment import JointID, torch, train
from geometry import descriptors, distance, transform
import numpy as np

TARGETS = (2, 3, 4)


def channels(x, sid, time):
    xy = np.where(x[:, 2:3] > 0, x[:, :2], np.nan).transpose(2, 0, 3, 1)
    norm = lambda v: np.linalg.norm(v, axis=-1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        torso = xy[:, :, [0, 3, 6, 9]]
        center = np.nanmean(torso, axis=2)
        center[np.isfinite(torso[..., 0]).sum(2) < 2] = np.nan
        shoulder = np.nanmean(xy[:, :, [0, 3]], axis=2)
        wrist = xy[:, :, [2, 5]]
        toward = center[:, ::-1] - center
        gap = norm(toward[:, 0])
        axis = toward / np.maximum(gap[:, None, None], .05)
        reach = np.nanmax(((wrist-shoulder[:, :, None])*axis[:, :, None]).sum(-1), axis=2)
        wrist_torso = np.nanmin(norm(wrist-center[:, ::-1, None]),axis=2)
        wrist_hand = np.nanmin(norm(wrist[:, 0, :, None]-wrist[:, 1, None]),axis=(1,2))
        contact = np.nanmin(wrist_torso,axis=1)
        shape = np.column_stack((gap, contact, np.nanmax(wrist_torso,axis=1), wrist_hand,
                                 wrist_hand-contact, np.nanmax(reach,axis=1), np.nanmin(reach,axis=1),
                                 np.abs(reach[:,0]-reach[:,1]), np.abs(wrist_torso[:,0]-wrist_torso[:,1])))
        def summarize(v):
            return np.nanquantile(v,[.10,.50,.90],axis=0).ravel()
        parts = [summarize(shape)]
        windows = 0
        contact_cut = np.nanquantile(contact,.25)
        for step in (2,4):
            spans = np.lib.stride_tricks.sliding_window_view(sid,2*step+1)
            good = (spans[:,0]>=0) & (spans==spans[:,:1]).all(1)
            good &= (time[step:-step]>time[:-2*step]) & (time[2*step:]>time[step:-step])
            before = shape[step:-step] - shape[:-2*step]
            after = shape[2*step:] - shape[step:-step]
            changes = np.column_stack((before, after, after-before))
            changes[~good] = np.nan
            near = contact[step:-step] <= contact_cut
            contact_changes = np.where(near[:,None],changes,np.nan)
            parts.extend((summarize(changes),summarize(contact_changes)))
            if step==2:
                windows = int(np.sum(good & np.isfinite(before[:,0]) & np.isfinite(after[:,0]) &
                                     np.isfinite(contact[step:-step])))
    return np.concatenate(parts), windows >= 3


def extract(batch):
    features, support = zip(*(channels(x,s,t) for x,s,t in zip(batch['x'],batch['sid'],batch['time'])))
    return {'motion':np.stack(features),'geometry':np.stack([descriptors(c) for c in batch['x']])}, np.asarray(support)


def fit(features, y, use):
    kernels = []
    state = {}
    for view, values in features.items():
        block,k = old.normalize_fit(values[use])
        kernels.append(k)
        state.update({f'{view}_{key}':v for key,v in block.items()})
    labels = (y[use]==1).astype(float)
    npos = labels.sum()
    if not 0 < npos < len(labels):
        raise ValueError('Both training classes are required')
    weights = np.where(labels==1,len(labels)/(2*npos),len(labels)/(2*(len(labels)-npos)))
    state['dual'] = np.linalg.solve(np.mean(kernels,axis=0)+np.diag(.05/weights),labels)
    return state


def evidence(features, state):
    kernels = []
    for key,v in features.items():
        scaled = transform(v,state[key+'_med'],state[key+'_scale']).astype(np.float64)
        kernels.append(np.exp(-distance(scaled,state[key+'_train'])/state[key+'_bw']))
    return np.mean(kernels,axis=0) @ state['dual']


def apply(p, valid, supported, score, threshold):
    baseline = np.where(valid,p.argmax(1),-1)
    allowed = valid & supported & np.isin(baseline,TARGETS)
    promote = allowed & (score > threshold)
    labels = np.where(promote,1,baseline)
    margin = p[:,:2].max(1)-p[:,2:].max(1)
    new_margin = np.where(allowed,np.maximum(margin,score-threshold),margin)
    return baseline, labels, allowed, np.where(valid,margin,np.nan), np.where(valid,new_margin,np.nan)


def baseline335(batch):
    x = batch['x']
    if x.ndim!=5 or x.shape[1:]!=(2,3,32,12) or len(x)==0 or not np.isfinite(x).all() or not np.isin(x[:,:,2],(0,1)).all():
        raise ValueError('Expected nonempty, finite common-joint inputs with binary masks')
    if any(batch[k].shape!=(len(x),32) or not np.isfinite(batch[k]).all() for k in ('sid','time')):
        raise ValueError('Invalid segment indices or sampling times')
    source=PREVIOUS/'run'
    lock=old.read(source/'FREEZE.json')
    assert old.sha(source/'model335.npz')==lock['files']['model335.npz']
    data=dict(zip(('geom','part','series'),map(np.stack,zip(*(old.describe(clip) for clip in x)))))
    with np.load(source/'model335.npz') as model:
        g=old.predict(data,model)[lock['chosen']]
    rel='runs/joint_id_17/best.pt'
    assert old.sha(old.OLD/rel)==old.read(old.OLD/'SELECTION_FREEZE.json')['files'][rel]
    net=JointID()
    net.load_state_dict(torch.load(old.OLD/rel,weights_only=True)['state_dict'])
    inputs={k:torch.as_tensor(batch[k]) for k in ('x','sid','time')}
    inputs['y']=torch.zeros(len(x),dtype=torch.long)
    p=train.predict(net,inputs)
    return old.prob(np.log(p.clip(1e-20))+4*g), x[:,:,2].any((1,2,3))
