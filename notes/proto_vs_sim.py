# PROTOTYPE: measured rows vs simulation of CG Table 2.
import sys, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__)); sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
from proto_measured import run
from generators import serial_line_from_pr
p=[0.0125,0.005,0.02,0.01,0.01]; r=[0.2,0.05,0.2,0.1,0.08]; N=np.array([15,20,10,15])
MU={1:[1.111,1.667,1,1.428,1.25],2:[1.25,1.111,1.667,1,1.428],3:[1.428,1.25,1.111,1.667,1],
    4:[1,1.428,1.25,1.111,1.667],5:[1.667,1,1.428,1.25,1.111],6:[2,10,3,1,5]}
SIM={1:(0.857,[12.1859,18.6721,1.1896,2.6398]),2:(0.8582,[13.9252,15.0433,8.8399,1.3212]),
     3:(0.8573,[14.3241,17.6127,5.3609,11.9746]),4:(0.8938,[2.8562,8.0653,5.2313,1.0655]),
     5:(0.8748,[14.6496,4.8799,4.3628,6.9768]),6:(0.8978,[14.6339,19.8579,9.8007,0.2153])}
CG={1:(0.85809,[11.946,18.618,1.1042,2.4878]),2:(0.8603,[13.954,15.1,9.1302,1.3258]),
    3:(0.8606,[14.345,17.721,5.1168,12.173]),4:(0.89852,[2.2772,7.9159,5.3552,1.0629]),
    5:(0.88146,[14.645,3.9722,4.241,7.3645]),6:(0.89796,[14.652,19.868,9.7999,0.21471])}
print("case | eP ours (min..max block) | eP CG | max|e nbar| ours | max|e nbar| CG")
for c in MU:
    it,P,nb,*_ = run(serial_line_from_pr(MU[c],p,r,N), maxit=40)
    Ps, ns = SIM[c]
    e = 100*(P-Ps)/Ps; eCG = 100*(CG[c][0]-Ps)/Ps
    en = np.abs(100*(np.array(nb)-ns)/N).max(); enCG = np.abs(100*(np.array(CG[c][1])-ns)/N).max()
    print(f"{c} | {e.min():+.2f}..{e.max():+.2f}% | {eCG:+.2f}% | {en:.2f}% | {enCG:.2f}%")
