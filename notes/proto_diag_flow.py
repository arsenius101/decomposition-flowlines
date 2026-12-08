# PROTOTYPE (not a project module): measured remote rows, script 'diag_flow'.
import sys, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__)); sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import measured
from pseudo import build_serial, solve_pseudo_block, update_from_block, flow_by_state
from spec import generator_from_rates, stationary_distribution
from generators import serial_line_from_pr
p=[0.0125,0.005,0.02,0.01,0.01]; r=[0.2,0.05,0.2,0.1,0.08]; N=[15,20,10,15]
spec=serial_line_from_pr([1.111,1.667,1,1.428,1.25],p,r,N)
Mu,Md=build_serial(spec); B=4
rec=[solve_pseudo_block(Mu[b],Md[b],N[b],warn=False) for b in range(B)]
for it in range(30):
    for b in range(1,B):
        update_from_block(Mu[b],Mu[b-1],Md[b-1],rec[b-1]); rec[b]=solve_pseudo_block(Mu[b],Md[b],N[b],warn=False)
    for b in range(B-2,-1,-1):
        update_from_block(Md[b],Md[b+1],Mu[b+1],rec[b+1]); rec[b]=solve_pseudo_block(Mu[b],Md[b],N[b],warn=False)
print("P", [round(x.sol.PR,5) for x in rec])
for m in range(1,4):   # machines M2..M4 sit between block m-1 (as Md) and block m (as Mu)
    _,Fo=flow_by_state(rec[m-1].sol, Mu[m-1].mu, Md[m-1].mu)
    Fi,_=flow_by_state(rec[m].sol, Mu[m].mu, Md[m].mu)
    lo, lu = Md[m-1].local_of_state, Mu[m].local_of_state
    print(f"M{m+1}: out of B{m} per local state", [round(Fo[lo==i].sum(),5) for i in range(2)],
          f" into B{m+1}", [round(Fi[lu==i].sum(),5) for i in range(2)])
    # time in each local state seen from each side
    print("    P(state) from block", m-1, [round(rec[m-1].sol.pi_d[lo==i].sum(),5) for i in range(2)],
          "from block", m, [round(rec[m].sol.pi_u[lu==i].sum(),5) for i in range(2)])
    for pm in (Md[m-1], Mu[m]):
        pi = stationary_distribution(generator_from_rates(pm.rates()))
        print(f"    isolated {pm.side}: P(local up)={pi[0]:.5f} P(local down)={pi[1]:.5f} P(remote)={pi[2:].sum():.5f} isolated rate={pi@pm.mu:.5f}")
