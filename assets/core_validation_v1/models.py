import torch
from torch import nn
import torch.nn.functional as F
from graph12 import Graph

ARMS = ['lite_plain','lite_aug','pair_aug','evidence_mask','evidence_time','ctrgcn']


def shift(x,offset):
    if offset == 0:
        return x
    y = torch.zeros_like(x)
    if offset > 0:
        y[:,:,offset:] = x[:,:,:-offset]
    else:
        y[:,:,:offset] = x[:,:,-offset:]
    return y


def temporal_allowed(mask,sid,offset):
    source = shift(mask,offset)
    if offset == 0:
        return source
    source_sid = shift(sid[:,None,:,None],offset)[:,0,:,0]
    ok = (sid >= 0) & (source_sid == sid)
    return source * ok[:,None,:,None]


class Block(nn.Module):
    def __init__(self,cin,cout,masked):
        super().__init__()
        self.masked = masked
        self.register_buffer('a',torch.tensor(Graph().A))
        self.spatial = nn.Conv2d(cin*3,cout,1,bias=False)
        self.temporal = nn.Conv2d(cout,cout,(5,1),padding=(2,0),bias=False)
        self.norm1 = nn.LayerNorm(cout)
        self.norm2 = nn.LayerNorm(cout)
        self.residual = nn.Conv2d(cin,cout,1,bias=False) if cin != cout else nn.Identity()

    @staticmethod
    def norm(x,layer):
        return layer(x.permute(0,2,3,1)).permute(0,3,1,2)

    def forward(self,x,mask,sid):
        if self.masked:
            x = x*mask
        parts=[]
        for a in self.a:
            z=torch.einsum('bctv,wv->bctw',x,a)
            if self.masked:
                denom=torch.einsum('bctv,wv->bctw',mask,a)
                z=z/denom.clamp_min(1e-6)*mask
            parts.append(z)
        z=F.relu(self.norm(self.spatial(torch.cat(parts,1)),self.norm1))
        if self.masked:
            z=z*mask
            out=torch.zeros_like(z);count=torch.zeros_like(mask)
            for k,offset in enumerate(range(-2,3)):
                valid=temporal_allowed(mask,sid,offset)
                out=out+F.conv2d(shift(z,offset)*valid,self.temporal.weight[:,:,k:k+1])
                count=count+valid
            out=out*5/count.clamp_min(1)
        else:
            out=self.temporal(z)
        out=F.relu(self.norm(out,self.norm2)+self.residual(x))
        return out*mask if self.masked else out


def relations(x,sid,time,masked,interval):
    xy=x[:,:,:2];m=x[:,:,2] > .5
    torso=[0,3,6,9]
    weights=m[:,:,:,torso].float()
    center=(xy[:,:,:,:,torso]*weights[:,:,None]).sum(-1)/weights.sum(-1).clamp_min(1)[:,:,None]
    cv=weights.sum(-1)>=2
    rel=[];valid=[]
    for p in range(2):
        other=1-p
        diff=center[:,other]-center[:,p]
        both=cv[:,p]&cv[:,other]
        vals=[diff[:,0],diff[:,1],torch.linalg.vector_norm(diff,dim=1)]
        masks=[both,both,both]
        for j in [2,5,8,11]:
            vals.append(torch.linalg.vector_norm(xy[:,p,:,:,j]-center[:,other],dim=1))
            masks.append(m[:,p,:,j]&cv[:,other])
        rel.append(torch.stack(vals,-1));valid.append(torch.stack(masks,-1))
    value=torch.stack(rel,1);valid=torch.stack(valid,1)
    value=value*valid
    delta=torch.zeros_like(value);dv=torch.zeros_like(valid)
    dt=time[:,1:]-time[:,:-1]
    allow=dt>0
    if masked:
        allow=allow&(sid[:,1:]>=0)&(sid[:,1:]==sid[:,:-1])
    dv[:,:,1:]=valid[:,:,1:]&valid[:,:,:-1]&allow[:,None,:,None]
    d=value[:,:,1:]-value[:,:,:-1]
    if interval:
        d=d/dt.clamp_min(1)[:,None,:,None]
    delta[:,:,1:]=d*dv[:,:,1:]
    features=torch.stack([value,delta,valid.float(),dv.float()],2)
    return features,valid


class Lite(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.pair=arm in ['pair_aug','evidence_mask','evidence_time']
        self.masked=arm in ['evidence_mask','evidence_time']
        self.interval=arm=='evidence_time'
        self.blocks=nn.ModuleList([Block(3,32,self.masked),Block(32,32,self.masked)])
        self.head=nn.Linear(32,6)
        self.drop=nn.Dropout(.2)
        if self.pair:
            self.edge_input=nn.Conv2d(4,16,1)
            self.edge_embedding=nn.Parameter(torch.zeros(1,16,1,7))
            self.edge_time=nn.Conv2d(16,16,(5,1),padding=(2,0),bias=False)
            self.edge_head=nn.Linear(16,6,bias=False)

    def forward(self,x,sid,time):
        b=x.shape[0];mask=x[:,:,2:3].reshape(b*2,1,32,12)
        z=x.reshape(b*2,3,32,12)
        s=sid[:,None].expand(-1,2,-1).reshape(b*2,32)
        for block in self.blocks:
            z=block(z,mask,s)
        if self.masked:
            pooled=(z*mask).sum((2,3))/mask.sum((2,3)).clamp_min(1)
        else:
            pooled=z.mean((2,3))
        logits=self.head(self.drop(pooled.reshape(b,2,-1).mean(1)))
        if self.pair:
            r,rv=relations(x,sid,time,self.masked,self.interval)
            r=r.reshape(b*2,4,32,7);rm=rv.reshape(b*2,1,32,7).float()
            e=F.relu(self.edge_input(r)+self.edge_embedding)
            if self.masked:
                e=e*rm;out=torch.zeros_like(e);count=torch.zeros_like(rm)
                for k,offset in enumerate(range(-2,3)):
                    valid=temporal_allowed(rm,s,offset)
                    out=out+F.conv2d(shift(e,offset)*valid,self.edge_time.weight[:,:,k:k+1])
                    count=count+valid
                e=F.relu(out*5/count.clamp_min(1))*rm
                ep=e.sum((2,3))/rm.sum((2,3)).clamp_min(1)
            else:
                ep=F.relu(self.edge_time(e)).mean((2,3))
            logits=logits+self.edge_head(self.drop(ep.reshape(b,2,-1).mean(1)))
        return logits


class CTR(nn.Module):
    def __init__(self):
        super().__init__()
        from vendor.ctrgcn import Model
        self.model=Model(num_class=6,num_point=12,num_person=2,graph='graph12.Graph',in_channels=3)

    def forward(self,x,sid,time):
        return self.model(x.permute(0,2,3,4,1).contiguous())


def create(arm):
    return CTR() if arm=='ctrgcn' else Lite(arm)


def augment(x,generator):
    x=x.clone();b=x.shape[0]
    x[:,:,:2]+=torch.randn(x[:,:,:2].shape,generator=generator)*.015
    for i in range(b):
        if torch.rand((),generator=generator)<.5:
            p=int(torch.randint(2,(),generator=generator));j=int(torch.randint(12,(),generator=generator))
            length=int(torch.randint(2,9,(),generator=generator));start=int(torch.randint(33-length,(),generator=generator))
            x[i,p,:,start:start+length,j]=0
        if torch.rand((),generator=generator)<.5:
            x[i]=x[i].flip(0)
    x[:,:,:2]*=x[:,:,2:3]
    return x
