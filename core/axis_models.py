import torch
from torch import nn
import torch.nn.functional as F


class Axis(nn.Module):
    def __init__(self,c,k,paired,stem=False):
        super().__init__()
        self.paired,self.stem=paired,stem
        n=c//2 if paired else c
        self.v=nn.Parameter(torch.randn(n,1,k,1)*.16)
        self.h=nn.Parameter(torch.randn(n,1,1,k if paired else k//2+1)*.16)
        with torch.no_grad():
            self.v[:,:,k//2,0]+= .6
            self.h[...,k//2]+= .6

    def forward(self,x):
        if self.paired:
            h=torch.cat([self.h,self.h.flip(3)],0)
            v=torch.cat([self.v,self.v],0)
            if self.stem:
                x=torch.cat((x,x),dim=1)
        else:
            h=torch.cat((self.h,self.h[...,:-1].flip(3)),3)
            v=self.v
        return F.conv2d(x,v*h,padding=v.size(2)//2,groups=x.size(1))


class PairMix(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.w=nn.Parameter(torch.empty(c//2,c,1,1).uniform_(-c**-.5,c**-.5))

    def forward(self,x):
        return F.conv2d(x,torch.cat((self.w,self.w.roll(x.size(1)//2,1)),0))


class Norm(nn.Module):
    def __init__(self,c,paired):
        super().__init__()
        self.paired=paired
        self.bn=nn.BatchNorm2d(c//2 if paired else c,affine=False)

    def forward(self,x):
        if not self.paired:
            return self.bn(x)
        a,b=x.chunk(2,1)
        u,v=self.bn(torch.cat((a,b),2)).chunk(2,2)
        return torch.cat((u,v),1)


def expand(code,d,nonlinear=False):
    if code.size(1)==d:
        return code
    z=code.tanh() if nonlinear else code
    pieces=[code,z.square(),z*z.roll(1,1),z*z.roll(2,1)-z.square(),
            z.pow(3),z.square()*z.roll(-1,1),z*z.roll(1,1).square(),z.pow(4)]
    return torch.cat(pieces,1)[:,:d]


class Student(nn.Module):
    def __init__(self,spec,groups):
        super().__init__()
        self.spec=spec
        f,c,depth,num,k1,k2,g,r,act,stat,head=spec
        self.paired=f=='pair'
        self.f=f
        self.act,self.stat,self.head=act,stat,head
        self.c=c
        d=self.d=3*c//2
        self.register_buffer('groups',groups.clone())
        self.color=nn.Conv2d(3,c//2 if self.paired else c,1,bias=False)
        self.input_filter=Axis(c,k1,self.paired,True)
        self.input_norm=Norm(c,self.paired)
        self.spatial=Axis(c,k2,self.paired)
        self.mix=nn.ModuleList(PairMix(c) if self.paired else nn.Conv2d(c,c,1,bias=False)
                               for i in range(num))
        self.normal=nn.ModuleList(Norm(c,self.paired) for _ in range(depth))
        if act in ('bn','silu'):
            self.inner=nn.ModuleList(Norm(c,self.paired) for _ in range(depth))
        if act=='prelu':
            self.neg=nn.Parameter(torch.full((c//2 if self.paired else c,),.1))
        self.steps={3:(1,1,1),4:(1,2,1),5:(1,2,2),6:(2,2,2)}[depth]
        self.g=nn.Parameter(torch.randn(20,g)*.25)
        self.z=nn.Parameter(torch.randn(100,r)*.4)
        self.gates=nn.Parameter(torch.zeros(4,2))
        self.stats=nn.ModuleList(nn.BatchNorm1d(2*d,affine=False) for _ in range(4))
        self.read=nn.BatchNorm1d(d,affine=False)
        if stat!='base':
            self.extra_norm=nn.BatchNorm1d(d,affine=False)
            self.extra=nn.Parameter(torch.zeros(2))
        if f=='wave':
            self.wave=nn.Parameter(torch.full((c,),.25))
        if f=='bilin':
            self.cross=nn.ModuleList(Norm(c,False) for _ in range(3))
        if head=='cos':
            self.scale=nn.Parameter(torch.tensor(4.0))

    def update(self,x,j):
        y=self.spatial(x)
        if self.act in ('bn','silu'):
            y=self.inner[j](y)
        if self.act=='prelu':
            y=F.prelu(y,self.neg.repeat(2) if self.paired else self.neg)
        elif self.act=='leaky':
            y=F.leaky_relu(y,.1)
        elif self.act=='silu':
            y=F.silu(y)
        elif self.act=='signed':
            y=F.relu(y)-.35*F.relu(-y).roll(1,1)
        else:
            y=F.relu(y)
        t=self.normal[j](self.mix[j%len(self.mix)](y))
        return F.relu(x+t)

    def observe(self,x):
        if self.paired:
            a,b=x.chunk(2,1)
            return torch.cat(((a+b)*.5,(a-b).abs()*.5),1)
        return x

    def extra_features(self,x):
        if self.stat=='corr':
            y=x-x.mean((2,3),keepdim=True)
            a=(y*y.roll(1,1)).mean((2,3))
            b=(y*y.roll(2,1)).mean((2,3))
        elif self.stat=='grid':
            y=F.avg_pool2d(x,2)
            a=y.var((2,3),unbiased=False).add(1e-5).sqrt()
            b=x[:,:,2:6,2:6].mean((2,3))-x.mean((2,3))
        elif self.stat=='edge':
            a=x.diff(dim=2).abs().mean((2,3))
            b=x.diff(dim=3).abs().mean((2,3))
        elif self.stat=='energy':
            a=x.amax((2,3))-x.mean((2,3))
            b=x.square().mean((2,3)).add(1e-5).sqrt()
        return self.extra_norm(torch.cat((a,b[:,:self.c//2]),1))

    def forward(self,x):
        x=F.max_pool2d(F.relu(self.input_norm(self.input_filter(self.color(x)))),2)
        maps=[self.observe(x)]
        j=0
        for i,steps in enumerate(self.steps):
            for _ in range(steps):
                x=self.update(x,j)
                j+=1
            avg=F.avg_pool2d(x,2)
            if self.f=='wave':
                detail=(F.avg_pool2d(x.square(),2)-avg.square()).clamp_min(0).add(1e-5).sqrt()
                x=avg+self.wave.view(1,-1,1,1)*detail
            elif self.f=='bilin':
                x=F.relu(avg+.35*self.cross[i](avg*avg.roll(i+1,1)))
            elif self.f=='shift':
                a,b,c,d=avg.chunk(4,1)
                up=F.pad(b[:,:,1:],(0,0,0,1))
                down=F.pad(c[:,:,:-1],(0,0,1,0))
                x=avg*.6+.4*torch.cat((a,up,down,F.avg_pool2d(d,(1,3),1,(0,1))),1)
            else:
                x=avg
            maps.append(self.observe(x))
        g=expand(self.g,self.d,True)[self.groups]
        z=expand(self.z,self.d,self.head=='tanh')
        weight=g+z
        if self.head=='couple':
            weight=weight+.6*torch.tanh(g)*z.roll(1,1)
        elif self.head=='cos':
            weight=F.normalize(weight,dim=1)*self.scale
        x=maps[-1]
        tb=(x[:,:self.c//2,0]-x[:,:self.c//2,1]).mean(2)
        feature=self.read(torch.cat((x.mean((2,3)),tb),1))
        logits=F.linear(feature,weight)
        for i,(v,norm) in enumerate(zip(maps,self.stats)):
            upper,lower=v.chunk(2,2)
            std,mean=torch.std_mean(v,dim=(2,3),unbiased=False)
            a,b=norm(torch.cat((mean,std,(upper-lower).mean((2,3))),1)).chunk(2,1)
            logits=logits+self.gates[i,0]*F.linear(a,weight.roll(i+1,1))
            logits=logits+self.gates[i,1]*F.linear(b,g.roll(2*i,1)*z)
        if self.stat!='base':
            t=self.extra_features(maps[1])
            logits=logits+F.linear(t,self.extra[0]*g.roll(3,1)+self.extra[1]*z.roll(2,1))
        return logits


def build(arch,groups):
    _,f,c,depth,m,k,g,r,act,stat,head=arch.split('_')
    spec=[f,int(c),int(depth),int(m),int(k[0]),int(k[1]),int(g),int(r),act,stat,head]
    return Student(spec,groups)
