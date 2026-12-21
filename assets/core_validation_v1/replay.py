import hashlib
import json
import time
import numpy as np
import torch
from models import create
from train import OUT,load,predict


class Legacy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from vendor.legacy_backbone import SkeletonActionModel
        self.base=SkeletonActionModel(num_classes=6,num_nodes=12,hidden=32,layers=2,window=32)

    def forward(self,x,sid,time):
        return self.base(x.reshape(-1,3,32,12)).reshape(len(x),2,6).mean(1)


def main():
    torch.set_num_threads(4);frozen=json.loads((OUT/'EVALUATION_FREEZE.json').read_text());rows=[]
    legacy=json.loads((OUT/'LEGACY_ADDENDUM.json').read_text())
    assert hashlib.sha256((OUT/'vendor/legacy_backbone.py').read_bytes()).hexdigest()==legacy['source_sha256']
    datasets={role:load(role) for role in ['evaluation','external_ntu']}
    for key,expected in frozen['weights_sha256'].items():
        directory=OUT/'runs'/key;checkpoint=directory/'best.pt'
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==expected
        ck=torch.load(checkpoint,weights_only=True);model=Legacy() if ck['arm']=='legacy_core' else create(ck['arm'])
        model.load_state_dict(ck['state_dict']);start=time.perf_counter()
        for role,data in datasets.items():
            p=predict(model,data)
            with np.load(directory/(role+'_predictions.npz')) as f:
                assert np.array_equal(f['y'],data['y'].numpy())
                error=float(np.max(np.abs(f['p']-p)));np.testing.assert_allclose(f['p'],p,atol=1e-6,rtol=0)
            rows.append(dict(run=key,split=role,max_probability_difference=error))
        print(key,'verified',round(time.perf_counter()-start,2),flush=True)
    report=dict(status='passed',replayed_predictions=rows,checkpoints=len(frozen['weights_sha256']),thresholds_unchanged=True,scope='verification only; no refitting, threshold search or model selection')
    (OUT/'REPLAY_AUDIT.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
