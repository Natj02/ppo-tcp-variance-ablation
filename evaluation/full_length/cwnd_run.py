import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import gc2; from multiprocessing import get_context
def go(a):
    import cc_env
    gc2.NL=gc2.D.G/"out/cwnd"; gc2.G=gc2.D.G/"cw/root"; cc_env.BINARY=str(gc2.G/"gc_sim")
    return gc2.do(a)
if __name__=="__main__":
    with get_context("spawn").Pool(2) as p: print(p.map(go,[("proposed",0,"loss_high",0,24000),("cubic",0,"loss_high",0)]))
