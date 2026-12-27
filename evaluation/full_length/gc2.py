"""No-limit set with per-RTT logging. gc2.py check | base W | rl LO HI W"""
import importlib.util,sys,os
from pathlib import Path
_s=importlib.util.spec_from_file_location("gcdrv",Path(__file__).with_name("gc.py")); D=importlib.util.module_from_spec(_s); sys.modules["gcdrv"]=D; _s.loader.exec_module(D)
import json,time,signal,subprocess
from multiprocessing import get_context
G=D.G; NL=G/"out/nl"; SC=D.SC; M={}
def links():
    from cc_env import eval_scenarios,NOMINAL
    return {**eval_scenarios(),"NOMINAL":NOMINAL}
def f(sub,v,s,sc,e,x): return NL/sub/f"{v}_{s}_{sc}_{e}.{x}"
def save(v,s,sc,e,r):
    p=f("ep",v,s,sc,e,"json"); t=p.with_suffix(".tmp"); t.write_text(json.dumps(r)); t.rename(p)
def extra(v,s,sc,e,k): return [f"--gcLog={f('log',v,s,sc,e,'csv')}",f"--gcLogNs={round(k.rtt_ms*1e6)}"]
def rl(a):
    v,s,sc,e,port=a
    if f("ep",v,s,sc,e,"json").exists(): return a
    from cc_env import TcpCcEnv,RewardCfg
    if (v,s) not in M: M.clear(); M[(v,s)]=D.load(v,s)
    model,vn=M[(v,s)]; k=links()[sc]; signal.signal(signal.SIGALRM,D.boom)
    for attempt in range(3):
        env=TcpCcEnv(RewardCfg(delta=D.TAG[v][1],n_var=20),seed=s,port=port,fixed_link=k); env.no_limit=True
        raw=f("raw",v,s,sc,e,"txt"); raw.unlink(missing_ok=True); env.gc_out=str(raw); env.gc_extra=extra(v,s,sc,e,k); env._ep=2*e-1
        t0=time.time()
        try:
            signal.alarm(60); o,_=env.reset(); signal.alarm(7200); n=0; iv=0.0; te=tr=False
            while not(te or tr):
                act,_=model.predict(vn.normalize_obs(o[None]),deterministic=True)
                o,_,te,tr,i=env.step(act[0]); n+=1; iv+=i.get("interval_s",0.0)
            env._close_sim(); signal.alarm(0)
            save(v,s,sc,e,dict(ns3_run=s*100000+2*e,steps=n,sum_interval_s=iv,wall_s=time.time()-t0,full=D.counters(raw)["end"])); return a
        except Exception as x:
            signal.alarm(0); env._close_sim(); print("RETRY",v,s,sc,e,attempt,repr(x),flush=True)
            if attempt==2: raise
def base(a):
    v,s,sc,e=a
    if f("ep",v,s,sc,e,"json").exists(): return a
    from cc_env import EP_STEPS,ACCESS_BW_MBPS,ACCESS_DELAY_MS,MTU_BYTES
    k=links()[sc]; raw=f("raw",v,s,sc,e,"txt"); raw.unlink(missing_ok=True); t0=time.time()
    dur=max(60.0,EP_STEPS*(k.rtt_ms/1000.0)*1.5+30.0)
    subprocess.run([str(G/"gc_sim"),f"--run={s*100000+2*e}",f"--transport_prot={D.TR[v]}",
      f"--bottleneck_bandwidth={k.bw_mbps:.4f}Mbps",f"--bottleneck_delay={k.bottleneck_delay_ms:.4f}ms",
      f"--access_bandwidth={ACCESS_BW_MBPS:.1f}Mbps",f"--access_delay={ACCESS_DELAY_MS}ms",f"--queueSize={k.queue_pkts}",
      f"--error_p={k.loss_rate:.5f}",f"--mtu={MTU_BYTES}",f"--duration={dur:.1f}","--data=0",f"--gcOut={raw}",*extra(v,s,sc,e,k)],
      cwd=str(G/"cwd"),env={**os.environ,"LD_LIBRARY_PATH":str(G/"lib")},check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=900)
    save(v,s,sc,e,dict(ns3_run=s*100000+2*e,wall_s=time.time()-t0,full=D.counters(raw)["end"])); return a
def do(a): return rl(a) if a[0] in D.TAG else base(a)
def pool(jobs,w):
    t=time.time()
    with get_context("spawn").Pool(w) as p:
        for i,a in enumerate(p.imap_unordered(do,jobs)): print(time.strftime("%T"),i+1,"/",len(jobs),a,flush=True)
    print("PHASE",sys.argv[1:],"s",round(time.time()-t),flush=True)
if __name__=="__main__":
    c=sys.argv[1]
    if c=="check": pool([("proposed",0,"NOMINAL",0,23000),("vanilla",0,"NOMINAL",0,23010),("cubic",0,"q_low",0),("bbr",0,"q_low",0)],4)
    if c=="base": pool([(v,s,sc,e) for sc in ["loss_low"]+[x for x in SC if x!="loss_low"] for v in D.TR for s in range(10) for e in range(10)],int(sys.argv[2]))
    if c=="rl":
        lo,hi,w=map(int,sys.argv[2:5]); o=["bw_high","lat_high","loss_low","q_low","loss_high","lat_low","bw_low"]
        J=[(v,s,sc,e) for sc in o for v in("proposed","vanilla") for s in range(10) for e in range(lo,hi)]
        pool([j+(20000+i,) for i,j in enumerate(J)],w)
