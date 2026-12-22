import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import game_state_analysis as g, numpy as np, pandas as pd, collections
ms = g.load_matches("Premier League")
P1=[];P2=[];full=[];goals=0;drop_s=[];gapstats=collections.Counter();gaps_all=[];restart=collections.Counter();ip=[];overlap=0;p1_after45=0;p1ev=0;nwin_overlap=0
for m in ms:
    ev,p1=g.match_events(m["match_id"])
    end=max(e["_t"] for e in ev); P1.append(p1); P2.append(end-p1); full.append(end)
    p1_after45 += sum(1 for e in ev if e["period"]==1 and e["_tp"]>=2700); p1ev+=sum(1 for e in ev if e["period"]==1)
    gt=sorted(e["_t"] for e in ev if g.is_goal(e)); goals+=len(gt)
    # dropped seconds = union of windows clipped
    iv=sorted((max(0,x-120),min(end,x+120)) for x in gt); tot=0;cur=None
    for a,b in iv:
        if cur and a<=cur[1]: cur[1]=max(cur[1],b)
        else:
            if cur: tot+=cur[1]-cur[0]
            cur=[a,b]
    if cur: tot+=cur[1]-cur[0]
    drop_s.append(tot)
    play=[e for e in ev if e["type"]["name"] not in g.NON_PLAY]
    s=0
    for a,b in zip(play[:-1],play[1:]):
        if a["period"]!=b["period"]: continue
        d=b["_t"]-a["_t"]
        if g.is_restart(b):
            ty=b["type"]["name"]; k=b["pass"].get("type",{}).get("name") if ty=="Pass" else (b["shot"]["type"]["name"] if ty=="Shot" else ty)
            restart[k]+=1; gapstats["dead_s"]+=d; gapstats["dead_n"]+=1
        else:
            gaps_all.append(d); s+=min(d,10)
            if d>10: gapstats["capped_n"]+=1; gapstats["capped_excess_s"]+=d-10
    ip.append(s)
n=len(ms); ga=np.array(gaps_all)
print("matches",n,"goals",goals)
print("P1 len min: mean %.2f min %.2f max %.2f"%(np.mean(P1)/60,np.min(P1)/60,np.max(P1)/60))
print("P2 len min: mean %.2f min %.2f max %.2f"%(np.mean(P2)/60,np.min(P2)/60,np.max(P2)/60))
print("full: mean %.2f"%(np.mean(full)/60))
print("P1 events after 45:00 share %.4f, per match %.1f"%(p1_after45/p1ev,p1_after45/n))
print("dropped clock min per match %.2f"%(np.mean(drop_s)/60))
print("in-play min per match %.2f (sd %.2f) share of clock %.3f"%(np.mean(ip)/60,np.std(ip)/60,np.sum(ip)/np.sum(full)))
print("restart gaps per match %.1f, mean dead gap %.1fs, dead min/match %.2f"%(gapstats["dead_n"]/n,gapstats["dead_s"]/gapstats["dead_n"],gapstats["dead_s"]/n/60))
print({k:round(v/n,1) for k,v in restart.most_common()})
print("in-play gaps per match %.0f; median %.2fs; p90 %.2f p99 %.2f; share >10s %.4f; capped per match %.1f; excess removed min/match %.2f"%(len(ga)/n,np.median(ga),np.percentile(ga,90),np.percentile(ga,99),(ga>10).mean(),gapstats["capped_n"]/n,gapstats["capped_excess_s"]/n/60))
for c in (5,10,20,1e9): print("cap",c,"in-play min/match %.2f"%(np.minimum(ga,c).sum()/n/60))

pd.DataFrame([dict(matches=n,goals=goals,p1_mean_min=np.mean(P1)/60,p1_min=np.min(P1)/60,p1_max=np.max(P1)/60,
  p2_mean_min=np.mean(P2)/60,full_mean_min=np.mean(full)/60,p1_stoppage_events_per_match=p1_after45/n,
  dropped_clock_min_per_match=np.mean(drop_s)/60,inplay_min_per_match=np.mean(ip)/60,inplay_share_of_clock=np.sum(ip)/np.sum(full),
  restarts_per_match=gapstats["dead_n"]/n,dead_min_per_match=gapstats["dead_s"]/n/60,inplay_gaps_per_match=len(ga)/n,
  gap_median_s=np.median(ga),gap_p90_s=np.percentile(ga,90),gap_p99_s=np.percentile(ga,99),share_gaps_over_10s=(ga>10).mean())]).T.rename(columns={0:"value"}).to_csv("results/timing_summary.csv")
pd.Series({k:v/n for k,v in restart.items()},name="per_match").to_csv("results/restarts_per_match.csv")
