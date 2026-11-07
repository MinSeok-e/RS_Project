"""Closed-form RLAE/RDLAE and DEQL linear recommenders.

Sources: Moon et al. SIGIR2023 RDLAE_SIGIR2023; Guo et al. ICLR2026 DEQL.
Algebraic adaptation: user-space Woodbury inverse and columnwise scalar
reduction of DEQL rank-two updates. This avoids dense item-square matrices.
"""
import numpy as np
from scipy.linalg import solve

class LinearAE:
    def __init__(self,x,config):
        self.x=np.asarray(x,np.float64);self.config=dict(config)
        pop=(self.x*self.x).sum(0);assert (pop>0).all()
        family=config['family'];reg=config['reg'];p=config.get('dropout',0.)
        if family=='deql':
            q=1-p;b2=config['b']**2;m=p+q*b2;s=q*q*m
            self.d=q*p*m*pop+reg*s
            self.z=self.x*np.sqrt(s)
        else:
            self.d=reg+p/(1-p)*pop;self.z=self.x
        zd=self.z/self.d
        a=np.eye(len(self.x))+zd@self.z.T
        self.iz=solve(a,zd,assume_a='pos')
        self.diag=1/self.d-(zd*self.iz).sum(0)
        assert (self.diag>0).all()
        if family=='deql':
            # Each solution column is e_i*identity_i + P[:,i]*coefficient_i.
            c=q*q*p*(b2-1);cd=c/s
            u=q*(b2-m)*pop-self.d/q
            v=q*p*p*(b2-1)*pop-self.d*cd
            s1i=1/q+u*self.diag;s2i=cd+v*self.diag
            ratio=s1i/(1+s2i)
            se=1/q-ratio*cd;sp=u-ratio*v
            te=-self.diag/(1+s2i)*cd;tp=1-self.diag/(1+s2i)*v
            k=c*((1-self.d*self.diag)/s-pop*self.diag)
            factor=sp*k/(1+tp*k)
            self.identity=se-factor*te;self.coefficient=sp-factor*tp
        else:
            self.coefficient=-np.maximum(self.d,(1-config.get('xi',0.))/self.diag)
            self.identity=np.ones_like(self.diag)
        assert np.isfinite(self.coefficient).all()

    def inverse_product(self,q):
        q=np.asarray(q,np.float64)
        return q/self.d-((q/self.d)@self.z.T)@self.iz

    def predict(self,q):
        return np.asarray(q)*self.identity+self.inverse_product(q)*self.coefficient

    def save(self,path):
        np.savez_compressed(path,x=self.x,d=self.d,z=self.z,iz=self.iz,diag=self.diag,identity=self.identity,coefficient=self.coefficient)

    @classmethod
    def load(cls,path,config):
        model=cls.__new__(cls);model.config=config
        with np.load(path) as f:
            for name in f.files:setattr(model,name,f[name].copy())
        return model
