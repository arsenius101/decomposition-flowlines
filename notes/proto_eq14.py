# PROTOTYPE (not a project module): measured remote rows, script 'eq14'.
"""Variant of eq. 14: right-hand side from the isolated chain of the opposite pseudo-machine."""
import sys, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__)); sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import pseudo
from spec import generator_from_rates, stationary_distribution
orig = pseudo.coherence
def coherence_literal(pm, nb, opp, sol):
    _, pi_R = orig(pm, nb, opp, sol)
    pio = stationary_distribution(generator_from_rates(opp.rates()))
    loc = opp.local_of_state
    pi_L = np.full(pm.n_local, np.nan)
    for i in range(pm.n_local):
        if pm.mu_local[i] > 0:
            rhs = (pio[loc == i] * opp.mu[loc == i]).sum()
            pi_L[i] = (rhs - sum(pi_R[n]*r.mu for n, r in enumerate(pm.remote) if r.local == i)) / pm.mu_local[i]
    return pi_L, pi_R
pseudo.coherence = coherence_literal
import measured
from proto_measured import run, time
from generators import serial_line_from_pr
measured.update_from_block = pseudo.update_from_block
if __name__ == "__main__":
    sys.argv = ["x", "uniform"]
    exec(open('/tmp/proto/measured.py').read().split('if __name__ == "__main__":')[1].replace('\n    ', '\n'))
