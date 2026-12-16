import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, statsmodels.api as sm
import freight_generation as fg
s2c,c2c=fg.load_states_metadata(); E=fg.load_employment_data(); gdp=fg.load_monetary_values(s2c); cen=fg.load_census_data(s2c)
XP,XA,_=fg.construct_datasets(s2c,E,gdp,cen); od=fg.create_OD_matrices(s2c,c2c)
L=[]
for c in [1,21,28,31,32,35]:
    P,A=fg.productions_attractions(od[c])
    for t,y,X in [("P",P,fg.production_regressors(c,XP)),("A",A,XA)]:
        D=sm.add_constant(X); pred=pd.Series(np.nan,index=y.index)
        for st in y.index:
            tr=y.index!=st; pred[st]=sm.OLS(y[tr],D.loc[tr]).fit().predict(D.loc[[st]]).iloc[0]
        e=y-pred; L.append(dict(code=c,t=t,lin_levels=1-(e**2).sum()/((y-y.mean())**2).sum(),neg=int((pred<0).sum())))
L=pd.DataFrame(L); print(L.round(3).to_string(index=False)); print(L.groupby("t").lin_levels.median().round(3))
