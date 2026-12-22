import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import game_state_analysis as g, pandas as pd
rows=[]
for cap, gb, ga in [(10,120,120),(5,120,120),(20,120,120),(10,0,120),(10,0,0)]:
    g.INPLAY_CAP = float(cap)
    m = g.load_matches("Premier League")
    df = g.prepare(g.build_cells("Premier League", gb, ga), m, verbose=False)
    tm = df.groupby(["match","team"]).ip_tot.sum().mean()
    r = g.run_models(df, families=("primary","secondary"))
    r = r[r.group=="ALL"]
    for _, x in r.iterrows():
        rows.append(dict(spec=f"cap{cap}_gap{gb}-{ga}", inplay_min=round(tm,1), metric=x.metric, state=x.state, eff=round(x.effect*(100 if x.kind=='share' else 1),2), holm=round(x.holm,3)))
d=pd.DataFrame(rows)
d.to_csv("results/sensitivity.csv",index=False)
print(d.groupby("spec").inplay_min.first())
p=d.pivot_table(index=["metric","state"],columns="spec",values="eff")
print(p.to_string())
p2=d.pivot_table(index=["metric","state"],columns="spec",values="holm")
print(p2.to_string())
