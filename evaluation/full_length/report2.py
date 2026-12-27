"""report2.py N_EPISODES SUFFIX -- per-episode CSV, summary (mean/SD over seeds), paired stats.
Fixed before results: seed is the unit (episodes averaged first); two-sided paired t-test, df=n-1; effect size = Cohen's dz;
Holm family 1 = all scenario tests (5 metrics x 3 comparators x 7 scenarios = 105); family 2 = overall tests (15)."""
import json,sys
import numpy as np, pandas as pd
from scipy import stats
from pathlib import Path
G=Path.home()/"goodput_check"; NL=G/"out/nl"; NE=int(sys.argv[1]); SUF=sys.argv[2]
SC=["bw_low","bw_high","lat_low","lat_high","q_low","loss_low","loss_high"]; V=["proposed","vanilla","cubic","bbr"]
REV=lambda rtt:rtt/2        # one-way return delay (ms); ACK path is unloaded
RTT={"lat_low":50.,"lat_high":500.}
R=[]; miss=[]
for v in V:
  for s in range(10):
    for sc in SC:
      for e in range(NE):
        p=NL/"ep"/f"{v}_{s}_{sc}_{e}.json"
        if not p.exists(): miss.append(p.stem); continue
        j=json.loads(p.read_text()); c=j["full"]; T=c["end_ns"]/1e9; dr=sum(x for k,x in c.items() if k.startswith("drop_"))
        L=np.loadtxt(NL/"log"/f"{p.stem}.csv",delimiter=",",ndmin=2); rtt0=RTT.get(sc,275.)
        b=np.diff(np.r_[0,L[:,1]])*8/(rtt0/1e3)/1e6
        m=L[:,5]>0; q=L[m,4]/L[m,5]/1e6+REV(rtt0); t=L[L[:,2]>0,2]/1e3
        r=dict(variant=v,seed=s,scenario=sc,episode=e,ns3_run=j["ns3_run"],end_time_s=T,steps=j.get("steps"),**{k:x for k,x in c.items() if k!="end_ns"},drops_data_total=dr,
          goodput_mbps=c["rx_bytes_inorder"]*8/T/1e6,drop_rate_pct=100*dr/c["pkts_sent"],rtt_ms=q.mean() if len(q) else np.nan,
          jitter_ms=np.abs(np.diff(q)).mean() if len(q)>1 else np.nan,tput_cv=b.std(ddof=1)/b.mean() if b.mean()>0 else np.nan,
          bins=len(b),bins_with_arrivals=int(m.sum()),zero_goodput_bins=int((b==0).sum()),
          tcp_sample_rtt_ms=t.mean() if len(t) else np.nan,tcp_sample_jitter_ms=np.abs(np.diff(t)).mean() if len(t)>1 else np.nan,bins_with_tcp_rtt_update=int((L[:,3]>0).sum()),
          unique_arrival_mbps=c["rx_bytes_unique_host"]*8/T/1e6,wall_s=j["wall_s"]); R.append(r)
        if v in("cubic","bbr"):
            o=json.loads((G/"out/ep"/f"{p.stem}.json").read_text())["full"]; assert o==c,("baseline counters differ",p.stem)
d=pd.DataFrame(R); d.to_csv(G/f"nolimit_episodes{SUF}.csv",index=False)
print("episodes",len(d),"missing",len(miss),miss[:5]); print("NaN:",d[["goodput_mbps","drop_rate_pct","rtt_ms","jitter_ms","tput_cv"]].isna().sum().to_dict(),"| all baseline counters equal earlier unlogged runs")
M=["goodput_mbps","drop_rate_pct","rtt_ms","jitter_ms","tput_cv"]; X=M+["unique_arrival_mbps","tcp_sample_rtt_ms","tcp_sample_jitter_ms"]
S=d.groupby(["variant","scenario","seed"])[X].mean().reset_index(); A=S.groupby(["variant","seed"])[X].mean().reset_index(); A["scenario"]="OVERALL"
S=pd.concat([S,A]); S.to_csv(G/f"nolimit_by_seed{SUF}.csv",index=False); O=SC+["OVERALL"]
g=S.groupby(["scenario","variant"])[X].agg(["mean","std"]).reindex(pd.MultiIndex.from_product([O,V],names=["scenario","variant"]))
f=g.copy(); f.columns=["_".join(c).replace("_std","_sd") for c in g.columns]; f.reset_index().to_csv(G/f"nolimit_summary{SUF}.csv",index=False)
for m in X:
    print("\n"+m); print(pd.DataFrame({v:[f"{g.loc[(sc,v),(m,'mean')]:.3f} ± {g.loc[(sc,v),(m,'std')]:.3f}" for sc in O] for v in V},index=O).to_string())
P=[]
for m in M:
    for c in V[1:]:
        for sc in O:
            z=S[S.scenario==sc].pivot(index="seed",columns="variant",values=m); x=(z["proposed"]-z[c]).dropna().to_numpy(); n=len(x); sd=x.std(ddof=1); h=stats.t.ppf(.975,n-1)*sd/np.sqrt(n)
            P.append(dict(metric=m,comparator=c,scenario=sc,n=n,mean_diff=x.mean(),ci_low=x.mean()-h,ci_high=x.mean()+h,sd_diff=sd,dz=x.mean()/sd,p_raw=2*stats.t.sf(abs(x.mean()/(sd/np.sqrt(n))),n-1),
              p_wilcoxon_raw=stats.wilcoxon(x).pvalue,seeds_proposed_higher=int((x>0).sum())))
P=pd.DataFrame(P)
def holm(p):
    p=np.asarray(p); i=np.argsort(p); a=np.minimum(1,np.maximum.accumulate(p[i]*(len(p)-np.arange(len(p))))); r=np.empty(len(p)); r[i]=a; return r
P["p_holm"]=0.
for k in(P.scenario=="OVERALL",P.scenario!="OVERALL"): P.loc[k,"p_holm"]=holm(P.loc[k,"p_raw"])
P.to_csv(G/f"nolimit_paired{SUF}.csv",index=False); pd.set_option("display.width",250)
print("\nPAIRED proposed - comparator"); print(P.drop(columns=["n","sd_diff"]).to_string(index=False,float_format=lambda x:f"{x:.4g}"))
