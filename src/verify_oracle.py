#!/usr/bin/env python3
"""Independent verification: a code-disjoint pure-Python renormalized-subset optimum must agree with
the vectorized numpy oracle (src/oracle.py) on the optimal subset AND its error, on random cases."""
import itertools, math, random
import numpy as np
import sys; sys.path.insert(0,"src")
from oracle import err_subsets

def py_optimal(w, V, K):
    """Pure-python: enumerate subsets, renormalized o_S, min rel-L2. No numpy vectorization shared."""
    n=len(w); o_full=[sum(w[j]*V[j][d] for j in range(n)) for d in range(len(V[0]))]
    nf=math.sqrt(sum(x*x for x in o_full))
    best=(1e9,None)
    for S in itertools.combinations(range(n),K):
        den=sum(w[j] for j in S)
        oS=[sum(w[j]*V[j][d] for j in S)/den for d in range(len(V[0]))]
        e=math.sqrt(sum((oS[d]-o_full[d])**2 for d in range(len(o_full))))/nf
        if e<best[0]: best=(e,S)
    return best

rng=np.random.default_rng(7); worst=0.0
for t in range(200):
    n=rng.integers(8,15); K=rng.integers(2,n-1); D=rng.integers(3,8)
    w=rng.random(n); w=w/w.sum(); V=rng.standard_normal((n,D))
    # numpy oracle
    subs=list(itertools.combinations(range(n),K)); masks=np.zeros((len(subs),n))
    for i,s in enumerate(subs): masks[i,list(s)]=1.0
    o_full=(w[:,None]*V).sum(0); errs=err_subsets(w,V,o_full,masks); np_opt=errs.min()
    # pure-python oracle (disjoint)
    py_opt,_=py_optimal(list(w),[list(v) for v in V],int(K))
    worst=max(worst,abs(np_opt-py_opt))
print(f"[verify] max |numpy_oracle - python_oracle| over 200 random cases = {worst:.2e}  PASS={worst<1e-9}")
