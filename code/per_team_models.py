import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import game_state_analysis as g, pandas as pd, numpy as np, statsmodels.formula.api as smf
ms=g.load_matches("Premier League")
df=g.prepare(g.build_cells("Premier League"),ms,verbose=False)
rows=[]
for T,d0 in df.groupby("team"):
    exp=d0.groupby("state3")["min"].sum()/38
    for name,num,den,kind in g.PRIMARY:
        d=d0[d0[den]>0].copy(); d["y"]=d[num]/d[den]
        r=smf.wls("y ~ C(state3, Treatment('level')) + C(band) + opp_str + home",data=d,weights=d[den]).fit(cov_type="cluster",cov_kwds={"groups":d["match"]})
        base=g.level_base(d,num,den)
        for s in ("trail","lead"):
            k=f"C(state3, Treatment('level'))[T.{s}]"
            sc=100/base if kind=="rate" else (100 if kind=="share" else 1)
            rows.append(dict(team=T,group=d0.group.iloc[0],pts=d0.str.iloc[0],metric=name,kind=kind,state=s,level=base*(100 if kind=="share" else 1),effect=r.params[k]*sc,lo=(r.params[k]-1.96*r.bse[k])*sc,hi=(r.params[k]+1.96*r.bse[k])*sc,p=r.pvalues[k],min_per_match=exp.get(s,0),level_min=exp.get("level",0)))
R=pd.DataFrame(rows)
R["holm"]=np.nan
for _,sub in R.groupby(["team","state"]): R.loc[sub.index,"holm"]=g.holm(sub.p.values)
R.to_csv("results/per_team_Premier_League_table.csv",index=False)
e=R.drop_duplicates(["team","state"]).pivot_table(index=["group","team"],columns="state",values="min_per_match").round(1)
e["level"]=R.drop_duplicates("team").set_index("team").level_min.round(1).reindex(e.index.get_level_values(1)).values
print(e)
print(R.groupby("team").apply(lambda x:(x.holm<0.05).sum()))
