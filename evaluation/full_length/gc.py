"""goodput_check driver. python gc.py pilot | rl | base | report"""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[k]="1"
import sys, csv, time, json, signal, subprocess, pickle
from multiprocessing import get_context
from pathlib import Path
G=Path.home()/"goodput_check"; OUT=G/"out"
SAVED=Path.home()/"thesis-cc/experiments/data/eval"      # read only
TAG={"proposed":("delta2.5_N20",2.5),"vanilla":("delta0_N20",0.0)}
TR={"cubic":"TcpCubic","bbr":"TcpBbr"}
SC=["bw_low","bw_high","lat_low","lat_high","q_low","loss_low","loss_high"]
CNT=["end_ns","rx_bytes_inorder","pkts_sent","drop_error_model","drop_bneck_qdisc","drop_bneck_devq",
 "drop_sender_qdisc","drop_sender_devq","drop_sinkaccess_qdisc","drop_sinkaccess_devq",
 "ackdrop_sink_qdisc","ackdrop_sink_devq","ackdrop_bneck_qdisc","ackdrop_bneck_devq","ackdrop_access_qdisc","ackdrop_access_devq","rx_bytes_unique_host"]
def ep_file(v,s,sc,e): return OUT/"ep"/f"{v}_{s}_{sc}_{e}.json"
def counters(p):
    r={}
    for l in open(p):
        x=l.strip().split(","); r[x[0]]=dict(zip(CNT,map(int,x[1:])))
    return r
def save(v,s,sc,e,rec):
    f=ep_file(v,s,sc,e); t=f.with_suffix(".tmp"); t.write_text(json.dumps(rec)); t.rename(f)
def boom(*a): raise TimeoutError("episode exceeded limit")
def load(v,s):
    from stable_baselines3 import PPO
    import torch; torch.set_num_threads(1)
    m=G/"models"/f"{TAG[v][0]}_seed{s}"
    vn=pickle.load(open(m/"vecnorm.pkl","rb")); vn.training=False
    return PPO.load(str(m/"final"),device="cpu"),vn
def episode(env,model,vn,v,s,sc,e,limit):
    raw=OUT/"raw"/f"{v}_{s}_{sc}_{e}.txt"; raw.unlink(missing_ok=True)
    t0=time.time(); signal.alarm(limit)
    env.gc_out=str(raw); env._ep=2*e-1        # evaluate.py double reset => ns-3 run index 2k
    o,_=env.reset(); n=0; iv=0.0; te=tr=False
    while not(te or tr):
        act,_=model.predict(vn.normalize_obs(o[None]),deterministic=True)
        o,_,te,tr,i=env.step(act[0]); n+=1; iv+=i.get("interval_s",0.0)
    env._close_sim(); signal.alarm(0)
    save(v,s,sc,e,dict(ns3_run=s*100000+2*e,steps=n,sum_interval_s=iv,wall_s=time.time()-t0,terminated=bool(te),end=counters(raw)["end"]))
def rl_job(a):
    v,s,scs,eps,port=a
    from cc_env import TcpCcEnv,RewardCfg,eval_scenarios
    model,vn=load(v,s); signal.signal(signal.SIGALRM,boom); L=eval_scenarios()
    for sc in scs:
        env=TcpCcEnv(RewardCfg(delta=TAG[v][1],n_var=20),seed=s,port=port,fixed_link=L[sc])
        for e in eps:
            if ep_file(v,s,sc,e).exists(): continue
            for attempt in range(3):
                try: episode(env,model,vn,v,s,sc,e,90); break
                except Exception as x:
                    signal.alarm(0); env._close_sim(); print("RETRY",v,s,sc,e,attempt,repr(x),flush=True)
                    if attempt==2: raise
        env.close()
def long_job(a):
    v,s,port=a
    from cc_env import TcpCcEnv,RewardCfg,NOMINAL
    model,vn=load(v,s); signal.signal(signal.SIGALRM,boom)
    env=TcpCcEnv(RewardCfg(delta=TAG[v][1],n_var=20),seed=s,port=port,fixed_link=NOMINAL); env.no_limit=True
    episode(env,model,vn,v,s,"LONGnominal",0,1500); env.close()
def base_job(a):
    v,s,sc,e=a
    if ep_file(v,s,sc,e).exists(): return a
    from cc_env import eval_scenarios,EP_STEPS,ACCESS_BW_MBPS,ACCESS_DELAY_MS,MTU_BYTES
    k=eval_scenarios()[sc]; T=json.loads(ep_file("proposed",s,sc,e).read_text())["end"]["end_ns"]
    raw=OUT/"raw"/f"{v}_{s}_{sc}_{e}.txt"; raw.unlink(missing_ok=True); t0=time.time()
    dur=max(60.0,EP_STEPS*(k.rtt_ms/1000.0)*1.5+30.0)
    subprocess.run([str(G/"gc_sim"),f"--run={s*100000+2*e}",f"--transport_prot={TR[v]}",
      f"--bottleneck_bandwidth={k.bw_mbps:.4f}Mbps",f"--bottleneck_delay={k.bottleneck_delay_ms:.4f}ms",
      f"--access_bandwidth={ACCESS_BW_MBPS:.1f}Mbps",f"--access_delay={ACCESS_DELAY_MS}ms",f"--queueSize={k.queue_pkts}",
      f"--error_p={k.loss_rate:.5f}",f"--mtu={MTU_BYTES}",f"--duration={dur:.1f}","--data=0",
      f"--gcOut={raw}",f"--gcSnapNs={T}"],cwd=str(G/"cwd"),env={**os.environ,"LD_LIBRARY_PATH":str(G/"lib")},
      check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=900)
    c=counters(raw); assert c["snap"]["end_ns"]==T
    save(v,s,sc,e,dict(ns3_run=s*100000+2*e,wall_s=time.time()-t0,same_elapsed=c["snap"],full=c["end"])); return a
def pool(fn,jobs,w):
    with get_context("spawn").Pool(w,maxtasksperchild=None) as p:
        for i,_ in enumerate(p.imap_unordered(fn,jobs)): print(time.strftime("%T"),i+1,"/",len(jobs),flush=True)
if __name__=="__main__":
    for d in("ep","raw"): (OUT/d).mkdir(parents=True,exist_ok=True)
    if sys.argv[1]=="pilot":
        s,sc,e=1,"bw_high",0
        t=time.time(); pool(rl_job,[("proposed",s,[sc],[e],18100),("vanilla",s,[sc],[e],18110)],2); print("rl phase",time.time()-t)
        t=time.time(); pool(base_job,[(v,s,sc,e) for v in TR],2); print("base phase",time.time()-t)
    if sys.argv[1]=="full":
        J=[(v,s,[sc],list(range(10))) for sc in SC for s in range(10) for v in TAG]
        t=time.time(); pool(rl_job,[j+(20000+i,) for i,j in enumerate(J)],8); print("RL PHASE s",time.time()-t,flush=True)
        B=[(v,s,sc,e) for sc in ["loss_low"]+[x for x in SC if x!="loss_low"] for v in TR for s in range(10) for e in range(10)]
        t=time.time(); pool(base_job,B,8); print("BASE PHASE s",time.time()-t,flush=True)

    if sys.argv[1]=="long":
        pool(long_job,[("proposed",0,21000),("vanilla",0,21010)],2)
