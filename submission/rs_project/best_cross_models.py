"""Selected numeric DCNv2 and xDeepFM scorers used by submission v96.
Same initialization and tensor operations as the validated local models.
RTDL MLP is provided by the existing attributed, MIT-licensed module.
"""
import torch
from torch import nn
from .confirmed_official_mlp import MLP

class Cross(nn.Module):
    def __init__(self,d):
        super().__init__();self.w=nn.Linear(d,d)
        nn.init.xavier_uniform_(self.w.weight,gain=.1);nn.init.zeros_(self.w.bias)
    def forward(self,x0,x):return x0*self.w(x)+x

class DCN(nn.Module):
    def __init__(self,c,d):
        super().__init__();assert c['kind']=='dcn_parallel' and c['rank']==0 and c['cross_layers']==2
        self.kind=c['kind'];self.cross=nn.ModuleList([Cross(d) for _ in range(c['cross_layers'])]);self.deep=MLP(d_in=d,d_out=None,n_blocks=3,d_block=128,dropout=.1);self.head=nn.Linear(128+d,1)
    def forward(self,x):
        crossed=x
        for block in self.cross:crossed=block(x,crossed)
        return self.head(torch.cat([crossed,self.deep(x)],-1)).squeeze(-1)

class CIN(nn.Module):
    def __init__(self,fields,widths):
        super().__init__();self.weights=nn.ParameterList();prev=fields
        for k,width in enumerate(widths):
            self.weights.append(nn.Parameter(torch.empty(width,prev,fields)))
            nn.init.trunc_normal_(self.weights[-1],std=.1,a=-.2,b=.2)
            prev=width//2 if k<len(widths)-1 else width
    def forward(self,x0):
        hidden=x0;pooled=[]
        for layer,w in enumerate(self.weights):
            b,_,d=x0.shape;out,_,fields=w.shape
            mixed=torch.nn.functional.linear(hidden.transpose(1,2),w.permute(0,2,1).reshape(out*fields,-1))
            cur=(mixed.reshape(b,d,out,fields).permute(0,2,3,1)*x0[:,None]).sum(2)
            if layer<len(self.weights)-1:hidden,direct=cur.chunk(2,dim=1)
            else:direct=cur
            pooled.append(direct.sum(-1))
        return torch.cat(pooled,dim=1)

class XDeepFM(nn.Module):
    def __init__(self,c,d):
        super().__init__();assert c['kind']=='xdeepfm';self.kind=c['kind'];self.embedding=nn.Parameter(torch.empty(d,10))
        nn.init.trunc_normal_(self.embedding,std=.1,a=-.2,b=.2)
        self.linear=nn.Linear(d,1);nn.init.zeros_(self.linear.weight);nn.init.zeros_(self.linear.bias)
        self.deep=nn.Sequential(nn.Linear(d*10,128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,1,bias=False))
        self.cin=CIN(d,[100,100,50]);self.cin_head=nn.Linear(150,1,bias=False)
    def forward(self,x):
        embedded=x[:,:,None]*self.embedding[None]
        cross=self.cin_head(self.cin(embedded)).flatten()
        return self.linear(x).flatten()+self.deep(embedded.flatten(1)).flatten()+cross

def model(c,d):return XDeepFM(c,d) if c['kind']=='xdeepfm' else DCN(c,d)
