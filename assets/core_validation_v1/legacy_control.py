import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import torch
from torch import nn
import train

SOURCE=train.OUT.parent/'transfer_2d_v1/backbone.py'
spec=importlib.util.spec_from_file_location('legacy_backbone',SOURCE)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class Legacy(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=module.SkeletonActionModel(num_classes=6,num_nodes=12,hidden=32,layers=2,window=32)

    def forward(self,x,sid,time):
        return self.base(x.reshape(-1,3,32,12)).reshape(len(x),2,6).mean(1)


if __name__=='__main__':
    torch.set_num_threads(4)
    record=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),arm='legacy_core',
        reason='Preserve an exact legacy backbone architecture control in addition to the reimplemented Lite ablations; added before any current evaluation scoring.',
        source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        conditions='same fresh initialization seeds, data, augmentations, optimizer, 30 epochs, selection and calibration as main protocol; no legacy weights',
        distinction='Original backbone only, with common new input and person-logit mean. Not the old per-person-normalized pretrained guarded deployment pipeline.')
    (train.OUT/'LEGACY_ADDENDUM.json').write_text(json.dumps(record,indent=2))
    train.create=lambda arm:Legacy()
    for seed in train.SEEDS:train.run('legacy_core',seed,30)
