import json
bad=0
for v,new,old,k in[("proposed","NOMINAL","LONGnominal","end"),("vanilla","NOMINAL","LONGnominal","end"),("cubic","q_low","q_low","full"),("bbr","q_low","q_low","full")]:
    a=json.load(open(f'out/nl/ep/{v}_0_{new}_0.json')); b=json.load(open(f'out/ep/{v}_0_{old}_0.json'))
    L=[list(map(int,l.split(','))) for l in open(f'out/nl/log/{v}_0_{new}_0.csv')]
    ok=a['full']==b[k] and a.get('steps')==b.get('steps') and a.get('sum_interval_s')==b.get('sum_interval_s'); bad+=not ok
    P=[x[4]/x[5]/1e6+137.5 for x in L if x[5]]
    print(v,"IDENTICAL" if ok else "DIFFERENT","bins",len(L),"with pkts",len(P),"pktRTT min/mean/max %.1f %.1f %.1f"%(min(P),sum(P)/len(P),max(P)),"n pkts",sum(x[5] for x in L),"tcp-sample mean %.1f"%(sum(x[2] for x in L if x[2]>0)/1e3/sum(x[2]>0 for x in L)))
assert not bad
