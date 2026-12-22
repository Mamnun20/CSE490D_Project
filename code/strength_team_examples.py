import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import game_state_analysis as g, pandas as pd, numpy as np, statsmodels.formula.api as smf
ms=g.load_matches("Premier League")
df=g.prepare(g.build_cells("Premier League"),ms,verbose=False)
keym=["possession share (in-play time)","field tilt","mean x of defensive actions","att-third pressures / opp poss","def actions / opp pass, own 60% (1/PPDA)","OP final-third entries / own poss"]
P={x[0]:x for x in g.PRIMARY}
OUT=[]
for T in ["Manchester City","Stoke City","AFC Bournemouth"]:
    d0=df[df.team==T]
    print(T, "mean opp pts by state", d0.groupby("state3").apply(lambda x:np.average(x.opp_str,weights=x["min"])).round(1).to_dict())
    for m in keym:
        _,num,den,kind=P[m]
        d=d0[d0[den]>0].copy(); d["y"]=d[num]/d[den]; base=g.level_base(d,num,den)
        sc=100/base if kind=="rate" else (100 if kind=="share" else 1)
        out=[]
        for f in ["y ~ C(state3, Treatment('level')) + C(band) + opp_str + home","y ~ C(state3, Treatment('level')) + C(band) + home"]:
            r=smf.wls(f,data=d,weights=d[den]).fit(cov_type="cluster",cov_kwds={"groups":d["match"]})
            out+= [r.params[f"C(state3, Treatment('level'))[T.{s}]"]*sc for s in ("lead","trail")]
            if "opp_str" in f: th=r.params["opp_str"]*10*sc
        OUT.append(dict(team=T,metric=m,lead_with=out[0],lead_without=out[2],trail_with=out[1],trail_without=out[3],per10_opp_pts=th))
        print(f"  {m:42s} lead {out[0]:+.2f} -> {out[2]:+.2f} | trail {out[1]:+.2f} -> {out[3]:+.2f} | per10opp {th:+.2f}")
pd.DataFrame(OUT).to_csv('results/strength_team_examples.csv',index=False)
# single-match example: a Man City match with goals of both
mm=[m for m in ms if "Manchester City" in (m["home_team"]["home_team_name"],m["away_team"]["away_team_name"]) and m["home_score"]>=1 and m["away_score"]>=1]
m=mm[0]; print(m["match_id"],m["match_date"],m["home_team"]["home_team_name"],m["home_score"],m["away_score"],m["away_team"]["away_team_name"])
ev,p1=g.match_events(m["match_id"]); print("p1 len",round(p1/60,2),"end",round(max(e['_t'] for e in ev)/60,2),"n events",len(ev))
print("goals",[(round(e["_t"]/60,2),e["team"]["name"]) for e in ev if g.is_goal(e)])
rows=pd.DataFrame(g.cells_for_match(m)); rows=rows[rows.team=="Manchester City"].fillna(0)
cols=["band","state","min","ip_own","ip_opp","poss_own","poss_opp","shots_op","xg_op","f3_op","box_op","fouls","ppda_da","ppda_pass","press_a3","tilt_own","tilt_opp","n_def","sum_defx"]
rows[cols].sort_values(['band','state']).to_csv('results/single_match_example_cells.csv',index=False)
print(rows[cols].sort_values(["band","state"]).round(2).to_string())
