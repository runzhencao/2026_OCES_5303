"""Periodic native-field CNN with action-conditioned pooling and no graph message passing."""
import torch
from torch import nn
from torch.nn import functional as F


class PeriodicCNN(nn.Module):
    def __init__(self, width=80):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv2d(a,b,3) for a,b in ((2,16),(16,24),(24,32)))
        self.core = nn.Linear(12+32,width)
        self.context = nn.Linear(12,32)
        self.participant = nn.Linear(width,16)
        self.operation = nn.Sequential(nn.Linear(41,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU())
        self.score = nn.Sequential(nn.Linear(4*width+75,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,4))

    def forward(self, image, phase, node, mask, ctx, member, dp, desc, ids, roles):
        grid=image
        for layer in self.convs:
            grid=F.relu(layer(F.pad(grid,(1,1,1,1),mode="circular")))
        local=(phase @ grid.flatten(2).transpose(1,2))/phase.sum(-1,keepdim=True).clamp_min(1e-8)
        h=F.relu(self.core(torch.cat((node,local),-1)))*mask.unsqueeze(-1)
        whole=h.sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        glob=torch.cat((whole,F.relu(self.context(ctx))),-1).unsqueeze(1).expand(-1,member.shape[1],-1)
        weights=member.sum(-1,keepdim=True).clamp_min(1)
        mean=member@h/weights
        spread=((member@(h*h)/weights-mean*mean).clamp_min(0)+1e-5).sqrt()
        parts=self.participant(h)
        batch=torch.arange(h.shape[0],device=h.device)[:,None,None]
        first=parts[batch,ids[...,0].clamp_min(0)]
        second=parts[batch,ids[...,1].clamp_min(0)]*(ids[...,1:]>=0)
        action=(self.operation(torch.cat((first+second,(first-second).abs(),roles),-1))*(ids[...,:1]>=0)).sum(2)
        return self.score(torch.cat((glob,mean,spread,dp@h,desc,action),-1))


def objective(scores, y):
    fem,top,feas,delta,deficit,primary,secondary,rho,geom=y.unbind(-1)
    rank=scores[...,0]
    best=torch.where(secondary.sum(-1,keepdim=True)>0,secondary,primary)
    active=best.sum(-1)
    listwise=torch.where(active>0,rank.masked_fill(fem==0,-1e9).logsumexp(-1)-(rank*best).sum(-1)/active.clamp_min(1),0)

    def ordering(value,mask):
        gap=value.unsqueeze(-2)-value.unsqueeze(-1)
        pairs=(mask.unsqueeze(-1)>0)&(mask.unsqueeze(-2)>0)&(gap>0)
        weight=gap.clamp(0,1)*pairs
        return (weight*F.softplus(rank.unsqueeze(-2)-rank.unsqueeze(-1))).sum((-2,-1))/pairs.sum((-2,-1)).clamp_min(1)

    def binary(pred, label, valid):
        return (F.binary_cross_entropy_with_logits(pred,label,reduction="none")*valid).sum(-1)/valid.sum(-1).clamp_min(1)

    regression=(F.smooth_l1_loss(scores[...,2],delta,reduction="none")*geom).sum(-1)/geom.sum(-1).clamp_min(1)
    return (listwise+ordering(deficit,fem*top*(deficit>0))+ordering(rho,fem*feas)
            +.35*binary(scores[...,1],feas,fem)+.35*binary(scores[...,3],top,geom)+.1*regression).mean()
