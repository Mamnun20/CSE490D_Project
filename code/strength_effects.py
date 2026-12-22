import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import game_state_analysis as g, numpy as np, pandas as pd
ms=g.load_matches("Premier League")
df=g.prepare(g.build_cells("Premier League"),ms,verbose=False)
print("exposure by band (clock min/team-match):",(df.groupby("band")["min"].sum()/760).round(2).to_dict())
print("in-play share by band:",(df.groupby("band").ip_tot.sum()/df.groupby("band")["min"].sum()).round(3).to_dict())
print("state share of clock by band:"); print((df.pivot_table(index="band",columns="state3",values="min",aggfunc="sum").pipe(lambda x:x.div(x.sum(1),axis=0))).round(3))
rows=[]
for name,num,den,kind in g.PRIMARY:
    r,d=g.fit_wls(df,num,den); base=g.level_base(d,num,den)
    b,se,p=r.params["opp_str"],r.bse["opp_str"],r.pvalues["opp_str"]
    sc=100/base if kind=="rate" else (100 if kind=="share" else 1)
    # no strength control
    d2=d.copy(); r2=g.smf.wls("y ~ C(state3, Treatment('level')) + C(band) + C(team) + home",data=d2,weights=d2[den]).fit(cov_type="cluster",cov_kwds={"groups":d2["match"]})
    k=lambda s:f"C(state3, Treatment('level'))[T.{s}]"
    rows.append(dict(metric=name,unit="%" if kind=="rate" else "pp" if kind=="share" else "units",
      per10opp=round(10*b*sc,2),p=round(p,4),
      trail_with=round(r.params[k('trail')]*sc,2),trail_without=round(r2.params[k('trail')]*sc,2),
      lead_with=round(r.params[k('lead')]*sc,2),lead_without=round(r2.params[k('lead')]*sc,2)))
pd.DataFrame(rows).to_csv('results/opponent_strength_effects.csv',index=False); print(pd.DataFrame(rows).to_string())
# Opp strength by state: are trailing minutes against stronger opponents?
print("mean opp pts by state (clock-weighted):",df.groupby("state3").apply(lambda x:np.average(x.opp_str,weights=x["min"])).round(2).to_dict())
res=pd.read_csv("results/models_Premier_League_table.csv"); res=res[res.family=="primary"]
for s in ("trail","lead"):
    t=res[res.state==s].pivot_table(index="metric",columns="group",values="effect",sort=False)
    h=res[res.state==s].pivot_table(index="metric",columns="group",values="holm",sort=False)
    print(s); print(t.round(3).to_string()); print(h.round(3).to_string())
# exposure by group/state
print((df.pivot_table(index="group",columns="state3",values="min",aggfunc="sum")/df.groupby("group").match.nunique().values[:,None]).round(1))
print(df.groupby(["group","state3"])["min"].sum().unstack().div(df.groupby("group")["min"].sum(),axis=0).round(3))
