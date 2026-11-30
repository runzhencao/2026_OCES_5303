"""Variable-width EventGNN with decision-time per-operation bindings and symmetric fusion pairs."""
import mlx.core as mx
import mlx.nn as nn

class M4(nn.Module):
    def __init__(self,width,depth):
        super().__init__()
        self.encoder=nn.Linear(12,width)
        self.passes=[nn.Linear(3*width,width) for _ in range(depth)]
        self.ctx=nn.Linear(12,32)
        self.participant=nn.Linear(width,16)
        self.operation=nn.Sequential(nn.Linear(2*16+9,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU())
        self.joint=nn.Sequential(nn.Linear(4*width+32+11+32,128),nn.ReLU(),
                                 nn.Linear(128,64),nn.ReLU(),nn.Linear(64,4))
    def __call__(self,node,edge,mask,ctx,member,dp,desc,ids,roles):
        h=nn.relu(self.encoder(node))*mask[...,None]
        for layer in self.passes:
            h=(h+nn.relu(layer(mx.concatenate([h,edge[:,0]@h,edge[:,1]@h],axis=-1))))*mask[...,None]
        whole=h.sum(1)/mx.maximum(mask.sum(1,keepdims=True),1)
        glob=mx.concatenate([whole,nn.relu(self.ctx(ctx))],-1)
        glob=mx.broadcast_to(glob[:,None,:],(h.shape[0],member.shape[1],glob.shape[-1]))
        weights=mx.maximum(member.sum(-1,keepdims=True),1)
        mean=member@h/weights
        spread=mx.sqrt(mx.maximum(member@(h*h)/weights-mean*mean,0)+1.e-5)
        parts=self.participant(h)
        batch=mx.arange(h.shape[0])[:,None,None]
        first=parts[batch,mx.maximum(ids[...,0],0)]
        second=parts[batch,mx.maximum(ids[...,1],0)]*(ids[...,1:]>=0)
        tokens=self.operation(mx.concatenate([first+second,mx.abs(first-second),roles],-1))
        action=(tokens*(ids[...,:1]>=0)).sum(2)
        return self.joint(mx.concatenate([glob,mean,spread,dp@h,desc,action],-1))
