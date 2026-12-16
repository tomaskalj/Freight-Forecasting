import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
import freight_generation as fg, freight_distribution as fd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
s2c, c2c = fg.load_states_metadata(); codes=list(s2c.values())
E=fg.load_employment_data(); gdp=fg.load_monetary_values(s2c); cen=fg.load_census_data(s2c)
XP,XA,_=fg.construct_datasets(s2c,E,gdp,cen); od=fg.create_OD_matrices(s2c,c2c)
SIX=[1,21,28,31,32,35]
tot_all=sum(od[c].to_numpy().sum() for c in od); print("all domestic tons (k)",round(tot_all), "n commodities",len(od))
rows=[]
for c in SIX:
    m=od[c].to_numpy(); rows.append(dict(code=c,name=c2c[c],tons=m.sum(),intra_share=np.trace(m)/m.sum(),zeroP=(m.sum(1)==0).sum(),zeroA=(m.sum(0)==0).sum()))
s=pd.DataFrame(rows); s["share_of_six"]=s.tons/s.tons.sum(); print(s.round(3)); print("six total",round(s.tons.sum()), "share of all", round(s.tons.sum()/tot_all,3))
# VIF
for lab,X in [("P (all)",np.log(XP)),("P default",np.log(XP[fg.PRODUCTION_VARS_DEFAULT])),("A",np.log(XA))]:
    Z=sm.add_constant(X); print("VIF",lab,{col:round(vif(Z.values,i),2) for i,col in enumerate(Z.columns) if col!="const"})
# PPML coefficient tables
coef=[]
for c in SIX:
    P,A=fg.productions_attractions(od[c])
    for t,y,X in [("P",P,fg.production_regressors(c,XP)),("A",A,XA)]:
        r=sm.GLM(y,sm.add_constant(np.log(X)),family=sm.families.Poisson()).fit(cov_type="HC1")
        pr2=np.corrcoef(y,r.fittedvalues)[0,1]**2
        for v in X.columns: coef.append(dict(code=c,target=t,var=v,b=r.params[v],se=r.bse[v],p=r.pvalues[v],const=r.params["const"],pseudoR2=pr2))
coef=pd.DataFrame(coef); print(coef.round(3).to_string(index=False))
# LOO three forms
def loo(y,X,form):
    D=sm.add_constant(np.log(X)); pred=pd.Series(np.nan,index=y.index)
    for st in y.index:
        tr=y.index!=st
        if form=="linear": r=sm.OLS(y[tr],D.loc[tr]).fit(); pred[st]=r.predict(D.loc[[st]]).iloc[0]
        elif form=="loglog":
            k=tr&(y>0).to_numpy(); r=sm.OLS(np.log(y[k]),D.loc[k]).fit(); pred[st]=np.exp(r.predict(D.loc[[st]]).iloc[0])
        else: r=sm.GLM(y[tr],D.loc[tr],family=sm.families.Poisson()).fit(); pred[st]=r.predict(D.loc[[st]]).iloc[0]
    e=y-pred; return 1-(e**2).sum()/((y-y.mean())**2).sum()
L=[]
for c in SIX:
    P,A=fg.productions_attractions(od[c])
    for t,y,X in [("P",P,fg.production_regressors(c,XP)),("A",A,XA)]:
        L.append(dict(code=c,target=t,**{f:loo(y,X,f) for f in ["ppml","loglog","linear"]}))
L=pd.DataFrame(L); print(L.round(3).to_string(index=False)); print(L.groupby("target")[["ppml","loglog","linear"]].median().round(3))
# 2022 OD fit & trip length; Furness iterations
d=fd.load_distances(codes); dn=d.to_numpy(); par=pd.read_csv("distribution/deterrence_parameters.csv",index_col="sctg2")
F2=[]
for c in SIX:
    P,A=fg.productions_attractions(od[c]); F=fd.deterrence(dn,par.loc[c,"alpha"],par.loc[c,"beta_per_mile"])
    T,it,err=fd.furness(P.to_numpy(),A.to_numpy(),F,tol=1e-4,max_iterations=20000); O=od[c].to_numpy()
    F2.append(dict(code=c,cellR2=np.corrcoef(O.ravel(),T.ravel())[0,1]**2,mtl_obs=(O*dn).sum()/O.sum(),mtl_mod=(T*dn).sum()/T.sum(),
                   mtl_obs_inter=(O*dn)[~np.eye(51,dtype=bool)].sum()/O[~np.eye(51,dtype=bool)].sum(),mtl_mod_inter=(T*dn)[~np.eye(51,dtype=bool)].sum()/T[~np.eye(51,dtype=bool)].sum(),
                   intra_obs=np.trace(O)/O.sum(),intra_mod=np.trace(T)/T.sum()))
print(pd.DataFrame(F2).round(3).to_string(index=False))
its=[]
for sc in ["low","baseline","high"]:
    for yr in fg.FORECAST_YEARS:
        Pf,Af=fd.load_generations(sc,yr,c2c,codes)
        for c in SIX:
            P=Pf[c].to_numpy(); A=Af[c].to_numpy(); F=fd.deterrence(dn,par.loc[c,"alpha"],par.loc[c,"beta_per_mile"])
            T,it,err=fd.furness(P,A*P.sum()/A.sum(),F); its.append(dict(sc=sc,yr=yr,code=c,it=it,err=err,scale=P.sum()/A.sum()))
its=pd.DataFrame(its); print("furness iters", its.it.min(), its.it.max(), "scale range", its.scale.min().round(2), its.scale.max().round(2))
print(its[its.yr==2050].pivot(index="code",columns="sc",values="scale").round(2))
# 2050 baseline mean trip length
mt=[]
for c in SIX:
    T=pd.read_csv(f"distribution/baseline/od_sctg{c:02d}_2050.csv",index_col=0).to_numpy()
    mt.append(dict(code=c,mtl_2050=(T*dn).sum()/T.sum()))
print(pd.DataFrame(mt).round(0))
