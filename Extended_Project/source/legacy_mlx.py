"""Variable-size core graph and typed action head for lifecycle ranking on MLX."""
import mlx.core as mx
import mlx.nn as nn
import numpy as np

WIDTH=64
FEATURES=("node","edge","mask","ctx","member","dp","features")


class EventGNN(nn.Module):
    def __init__(self, *, node_features=10, context_features=10, action_features=12, outputs=3):
        super().__init__()
        self.encoder=nn.Linear(node_features,WIDTH)
        self.passes=[nn.Linear(3*WIDTH,WIDTH) for _ in range(2)]
        self.ctx=nn.Linear(context_features,32)
        self.joint=nn.Sequential(nn.Linear(4*WIDTH+32+action_features,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,outputs))

    def __call__(self,node,edge,mask,ctx,member,dp,features):
        h=nn.relu(self.encoder(node))*mask[:,:,None]
        for step in self.passes:
            h=(h+nn.relu(step(mx.concatenate([h,edge[:,0]@h,edge[:,1]@h],axis=-1))))*mask[:,:,None]
        whole=(h.sum(1)/mx.maximum(mask.sum(1,keepdims=True),1))[:,None]
        n=mx.maximum(member.sum(-1,keepdims=True),1)
        mean=(member@h)/n
        # Symmetric pair dispersion distinguishes two recipients while preserving order invariance.
        spread=mx.sqrt(mx.maximum((member@(h*h))/n-mean*mean,0)+1e-5)
        global_x=mx.broadcast_to(mx.concatenate([whole,nn.relu(self.ctx(ctx))[:,None]],-1),
                                 (h.shape[0],member.shape[1],WIDTH+32))
        return self.joint(mx.concatenate([global_x,mean,spread,dp@h,features],axis=-1))


def standardized(x,norm):
    return dict(x,node=((x["node"]-norm["node_mean"])/norm["node_scale"])*x["mask"][...,None],
                ctx=(x["ctx"]-norm["context_mean"])/norm["context_scale"])


def score_one(model,encoded,norm):
    inp=standardized(encoded,norm)
    result=np.array(model(*(mx.array(inp[k][None]) for k in FEATURES))[0])
    if not np.isfinite(result).all():raise FloatingPointError("Nonfinite lifecycle scores")
    return result
