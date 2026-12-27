"""figs.py scenario SUMMARY_CSV OUT | windows OUT.  Same physical size as the originals (220 dpi PNGs), saved at 300 dpi."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
G=Path.home()/"goodput_check"; K=0.5                      # originals: default matplotlib sizes on a 110-dpi canvas, stored as 220 dpi
plt.rcParams.update({"font.size":10*K,"axes.titlesize":12*K,"axes.labelsize":10*K,"xtick.labelsize":10*K,"ytick.labelsize":10*K,"figure.titlesize":13*K,
 "axes.linewidth":.8*K,"grid.linewidth":.8*K,"lines.linewidth":1.5*K,"lines.markersize":5*K,"patch.linewidth":1*K,
 "xtick.major.size":3.5*K,"ytick.major.size":3.5*K,"xtick.minor.size":2*K,"ytick.minor.size":2*K,"xtick.major.width":.8*K,"ytick.major.width":.8*K,"ytick.minor.width":.6*K,
 "xtick.major.pad":3.5*K,"ytick.major.pad":3.5*K,"ytick.minor.pad":3.4*K,"axes.labelpad":4*K,"axes.titlepad":6*K,"lines.markeredgewidth":1*K})
C={"proposed":"#1f77b4","vanilla":"#ff7f0e","cubic":"#2ca02c","bbr":"#d62728"}
if sys.argv[1]=="scenario":
    d=pd.read_csv(sys.argv[2]).set_index(["variant","scenario"]); S=["bw_high","bw_low","lat_high","lat_low","loss_high","loss_low","q_low"]
    fig,ax=plt.subplots(2,2,figsize=(1323/220,840/220)); fig.suptitle("Per-scenario performance across variants")
    for a,(m,l) in zip(ax.flat,[("goodput_mbps","Goodput (Mbps)"),("jitter_ms","Jitter (ms)"),("drop_rate_pct","Drop rate (%)"),("tput_cv","Coefficient of variation")]):
        for v in C: a.plot(range(len(S)),[d.loc[(v,s),m+"_mean"] for s in S],marker="o",color=C[v],label=v)
        a.set_ylabel(l); a.set_xticks(range(len(S)),S,rotation=45,ha="right",fontsize=8.5*K); a.grid(alpha=.3)
        if m=="jitter_ms": a.set_yscale("log")
    ax[0,0].legend(fontsize=8.5*K); out=sys.argv[3]
else:
    fig,ax=plt.subplots(2,1,figsize=(1143/220,749/220)); fig.suptitle("Within-episode dynamics under high loss"); out=sys.argv[2]
    for v,l in(("cubic","CUBIC"),("proposed","Proposed")):
        n=G/f"out/cwnd/log/{v}_0_loss_high_0.csv"; L=np.loadtxt(n,delimiter=","); w=np.loadtxt(str(n)+".cwnd",delimiter=","); w=w[w[:,1]>0]
        ax[0].plot(L[:,0]/1e9,np.diff(np.r_[0,L[:,1]])*8/.275/1e6,color=C[v],lw=1*K,label=l)
        ax[1].step(np.r_[w[:,0]/1e9,195.1],np.r_[w[:,1],w[-1,1]]/1440,where="post",color=C[v],lw=1*K,label=l)
    for a,t,y in((ax[0],"Goodput under 5% loss","Goodput (Mbps)"),(ax[1],"Congestion window under 5% loss","Congestion window (segments)")):
        a.set_title(t); a.set_ylabel(y); a.set_xlabel("Simulated time (s)"); a.grid(alpha=.3); a.legend(loc="upper right")
if sys.argv[1]=="windows": ax[1].set_ylim(top=2150)
fig.tight_layout(); fig.savefig(out,dpi=300)
