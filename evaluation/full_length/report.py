import json,sys,glob
import pandas as pd
from pathlib import Path
G=Path.home()/"goodput_check"; OUT=G/"out"; SAVED=Path.home()/"thesis-cc/experiments/data/eval"
SC=["bw_low","bw_high","lat_low","lat_high","q_low","loss_low","loss_high"]
R=[]
for f in sorted((OUT/"ep").glob("*.json")):
    if "LONG" in f.name: continue
    v,s,rest=f.stem.split("_",2); sc,e=rest.rsplit("_",1); j=json.loads(f.read_text())
    for w in("end","same_elapsed","full"):
        if w not in j: continue
        c=dict(j[w]); T=c.pop("end_ns")/1e9
        drops=[c[k] for k in c if k.startswith("drop_")]
        R.append(dict(variant=v,window={"end":"episode"}.get(w,w),seed=int(s),scenario=sc,episode=int(e),ns3_run=j["ns3_run"],
          end_time_s=T,steps=j.get("steps"),sum_interval_s=j.get("sum_interval_s"),**c,drops_data_total=sum(drops),
          goodput_mbps=c["rx_bytes_inorder"]*8/T/1e6,unique_arrival_mbps=c["rx_bytes_unique_host"]*8/T/1e6,
          drop_rate_pct=100*sum(drops)/c["pkts_sent"],wall_s=j["wall_s"]))
d=pd.DataFrame(R); d.to_csv(G/"episodes.csv",index=False)
d["label"]=d.variant+d.window.map({"episode":"","same_elapsed":" (same time)","full":" (full)"})
print("rows",len(d)); print(d.groupby(["label","scenario"]).size().unique(), "unique<inorder rows:",(d.rx_bytes_unique_host<d.rx_bytes_inorder).sum())
# reproduction check
n=ok=0; bad=[]
for v in("proposed","vanilla"):
    for s in range(10):
        q=pd.read_csv(SAVED/f"{v}_seed{s}_telemetry.csv",usecols=["scenario","episode","interval_s"]).groupby(["scenario","episode"]).interval_s.agg(["size","sum"])
        for r in d[(d.variant==v)&(d.seed==s)].itertuples():
            if (r.scenario,r.episode) in q.index:
                n+=1; a=q.loc[(r.scenario,r.episode)]
                if abs(a["sum"]-r.sum_interval_s)<1e-6: ok+=1
                else: bad.append((v,s,r.scenario,r.episode,int(a["size"]),r.steps,round(a["sum"],3),round(r.sum_interval_s,3)))
print("matches saved telemetry:",ok,"of",n,bad[:8])
M=["goodput_mbps","drop_rate_pct","unique_arrival_mbps","end_time_s"]
sm=d.groupby(["label","scenario","seed"])[M].mean().reset_index()
al=sm.groupby(["label","seed"])[M].mean().reset_index(); al["scenario"]="ALL (mean of 7)"
sm=pd.concat([sm,al]); g=sm.groupby(["scenario","label"])[M].agg(["mean","std"]); g.columns=["_".join(c).replace("std","sd") for c in g.columns]
order=SC+["ALL (mean of 7)"]; lab=["proposed","vanilla","cubic (same time)","bbr (same time)","cubic (full)","bbr (full)"]
g=g.reindex(pd.MultiIndex.from_product([order,lab],names=["scenario","variant"])); g.reset_index().to_csv(G/"summary.csv",index=False)
pd.set_option("display.width",250); print(g.round(3).to_string())
W=[]
p=lambda l,m:sm[sm.label==l].pivot(index="scenario",columns="seed",values=m)
for m,sign in(("goodput_mbps",1),("drop_rate_pct",-1),("unique_arrival_mbps",1)):
    for b in("vanilla","cubic (same time)","bbr (same time)"):
        x=(sign*(p("proposed",m)-p(b,m))>1e-12).sum(axis=1).reindex(order); x.name=f"{m}|{b}"; W.append(x)
W=pd.concat(W,axis=1); W.index.name="scenario"; W.to_csv(G/"wins.csv"); print(W.to_string())
