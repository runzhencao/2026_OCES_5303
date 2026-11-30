"""Read frozen M4 shards, preserving grouped requirements and independent initial roots."""
from collections import defaultdict
import numpy as np
import os
import resource
from functools import lru_cache
from pathlib import Path
import json
F = np.float32
COLS = 12

def read(path):
    return json.loads(path.read_text())
def layouts(n,c,t):
    return [(n,12),(2,n,n),(12,),(c,n),(c,n),(c,11),(t,COLS),(c,6)]

def map_file(path):
    return np.memmap(path,dtype="<f4",mode="r")

class Data:
    def __init__(self, root, sealed=False):
        PACK = root / 'data'
        INPUT = root
        self.records=[]
        self.maps=[]
        self.context=[]
        self.splits=defaultdict(lambda:defaultdict(list))
        self.roots=defaultdict(set)
        aliases=read(PACK/"q1_menu_aliases.json")
        excluded=read(PACK/"focus_evaluation_exclusions.json")
        shards=read(PACK/"dataset.json")["shards"]
        requirements=read(INPUT/"inventory.json")["legacy_requirements"]
        soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
        reserve=len(os.listdir("/dev/fd"))+32
        needed=len(shards)*2+reserve
        requested=needed if hard==resource.RLIM_INFINITY else min(hard,needed)
        if soft!=resource.RLIM_INFINITY and soft<requested:
            resource.setrlimit(resource.RLIMIT_NOFILE,(requested,hard));soft=requested
        self.mapped=lru_cache(maxsize=(needed if soft==resource.RLIM_INFINITY else max(1,soft-reserve)))(map_file)
        for key in shards:
            f=PACK/key
            source=len(self.maps)
            self.maps.append(f/"menus.f32")
            coff=0
            overlay=f/"parent_context.f32"
            self.context.append(overlay if overlay.is_file() else None)
            with (f/"index.jsonl").open() as idx:
                lines=idx.readlines()
            for i,line in enumerate(lines):
                import json
                m=json.loads(line)
                prior_off=coff
                if self.context[source] is not None:coff+=3+3*m["n"]
                self.roots[m["split"]].add(m["root"].split(":")[0])
                if (m["split"]=="sealed_test")!=sealed or key+"/"+str(i) in aliases or key+"/"+str(i) in excluded:continue
                if m.get("fem_refs") and m["reqs"]==[[0,0,0]]:m["reqs"]=requirements
                sizes=layouts(m["n"],m["c"],m["t"])
                shapes=[(s,int(np.prod(s))) for s in sizes]
                rec=len(self.records)
                self.records.append((source,m["off"],shapes,np.asarray(m["reqs"],F),m.get("parent_rho"),prior_off))
                n,c=m["n"],m["c"]
                bucket=((n+15)//16*16,(c+7)//8*8)
                self.splits[m["split"]][bucket].extend((rec,i) for i in range(len(m["reqs"])))
        if (self.roots["train"] & self.roots["dev"] or self.roots["sealed_test"] & (self.roots["train"]|self.roots["dev"])):
            raise ValueError("root appears in multiple splits")

    def example(self,r,i):
        source,off,shapes,reqs,rho,prior_off=self.records[r]
        data=self.mapped(self.maps[source]); values=[]
        for shape,size in shapes:
            values.append(data[off:off+size].reshape(shape));off+=size
        node,edge,ctx,member,dp,desc,tokens,raw=values
        ctx=ctx.copy();req=reqs[i];ctx[:3]=req
        overlay=self.context[source]
        if overlay is not None:
            overlay=self.mapped(overlay)
            ctx[4:7]=overlay[prior_off:prior_off+3]
            node=node.copy();n=len(node)
            node[:,-3:]=overlay[prior_off+3:prior_off+3+3*n].reshape(n,3)
        geom=raw[:,0]>0
        fem=geom & (raw[:,3:]>0).all(1) & (req>0).all()
        label=np.zeros((len(raw),9),F)
        topo=raw[:,1]>0
        deficit=np.zeros(len(raw),F)
        if fem.any():deficit[fem]=np.maximum(1-raw[fem,3:]/req,0).sum(1,dtype=F)
        feasible=fem & topo & (deficit==0)
        label[:,0]=fem;label[:,1]=topo;label[:,2]=feasible
        label[:,3]=np.where(geom,raw[:,2]-(ctx[3] if rho is None else F(rho)),0)
        label[:,4]=deficit
        avail=fem&topo
        if avail.any():label[:,5]=avail & (deficit==deficit[avail].min())
        if feasible.any():label[:,6]=feasible & (raw[:,2]==raw[feasible,2].min())
        label[:,7]=raw[:,2];label[:,8]=geom
        return node,edge,ctx,member,dp,desc,tokens,label

    def groups(self,split,bs,rng=None):
        jobs=[]
        for bucket,rows in self.splits[split].items():
            ix=rng.permutation(len(rows)) if rng is not None else range(len(rows))
            chunk=bs
            for start in range(0,len(rows),chunk):
                jobs.append((bucket,[rows[k] for k in ix[start:start+chunk]]))
        if rng is not None:rng.shuffle(jobs)
        return jobs

    def pack(self,job):
        (n,c),pairs=job;b=len(pairs)
        examples=[self.example(*pair) for pair in pairs]
        events=[np.bincount(x[-2][:,0].astype(np.int32),minlength=len(x[3])) for x in examples]
        k=max(1,max(int(a.max()) for a in events))
        node=np.zeros((b,n,12),F);edge=np.zeros((b,2,n,n),F);mask=np.zeros((b,n),F)
        ctx=np.zeros((b,12),F);member=np.zeros((b,c,n),F);dp=np.zeros_like(member)
        desc=np.zeros((b,c,11),F);ids=np.full((b,c,k,2),-1,np.int32);roles=np.zeros((b,c,k,9),F)
        labels=np.zeros((b,c,9),F)
        for j,(nodes,edges,context,m,d,a,ts,y) in enumerate(examples):
            nv=len(nodes);cv=len(m);node[j,:nv]=nodes;edge[j,:,:nv,:nv]=edges;mask[j,:nv]=1;ctx[j]=context
            member[j,:cv,:nv]=m;dp[j,:cv,:nv]=d;desc[j,:cv]=a;labels[j,:cv]=y
            if len(ts):
                # Every encoder emits all atomic operations for each candidate consecutively.
                cidx=ts[:,0].astype(np.int32)
                if (np.diff(cidx)<0).any():raise ValueError("candidate token order")
                starts=np.cumsum(events[j])-events[j]
                tidx=np.arange(len(ts))-starts[cidx]
                ids[j,cidx,tidx]=ts[:,1:3];roles[j,cidx,tidx]=ts[:,3:]
        return node,edge,mask,ctx,member,dp,desc,ids,roles,labels
