#!/usr/bin/env python3
"""attnoracle core: exact brute-force-optimal K-subset vs mass/value-norm heuristics for KV eviction.

Captures per-head attention weights w and value vectors v (eager) from Qwen2.5, and for each
(layer, head, query, budget K) compares reconstruction error of the RENORMALIZED attention output
o_S = (sum_{j in S} w_j v_j)/(sum_{j in S} w_j) vs the full output, for methods:
  A mass (top-K by w_j), B value-norm (top-K by w_j*||v_j||), C brute-force optimal, D StreamingLLM
  (sink+recent), E random. All exact for n<=~20 (vectorized C(n,K) enumeration).
"""
from __future__ import annotations
import sys, json, itertools
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
 "The quick brown fox jumps over the lazy dog and then keeps running through the forest at dawn.",
 "In distributed systems, consensus protocols like Raft and Paxos ensure a total order over log entries.",
 "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
 "To be or not to be, that is the question that has echoed through centuries of human thought and art.",
 "The mitochondria is the powerhouse of the cell, generating ATP through oxidative phosphorylation daily.",
 "aaa aaa aaa bbb bbb bbb ccc ccc ccc aaa aaa aaa bbb bbb bbb ccc ccc ccc repeated tokens stress sinks.",
 "Quantization maps high-precision weights to a small set of levels, trading accuracy for memory savings.",
 "{\"user\": {\"id\": 42, \"roles\": [\"admin\", \"editor\"], \"active\": true, \"score\": 3.14159}}",
]

def capture(model_id, dev):
    m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, attn_implementation="eager").to(dev).eval()
    tok = AutoTokenizer.from_pretrained(model_id)
    cfg = m.config; H=cfg.num_attention_heads; KV=cfg.num_key_value_heads
    D=getattr(cfg,'head_dim',cfg.hidden_size//H); nL=len(m.model.layers)
    return m, tok, H, KV, D, nL

def err_subsets(w, V, o_full, masks, renorm=True):
    # masks [nsub, n]; renormalized (deployed) or masked-sum o_S; rel-L2 error per subset
    WV = w[:,None]*V                         # [n, D]
    num = masks @ WV                         # [nsub, D]
    if renorm:
        den = masks @ w                      # [nsub]
        oS = num/den[:,None]
    else:
        oS = num                             # non-renormalized masked sum
    return np.linalg.norm(oS-o_full,axis=1)/(np.linalg.norm(o_full)+1e-12)

def topk_mask(scores, K, n):
    m=np.zeros(n); m[np.argsort(-scores)[:K]]=1; return m

def main():
    model_id=sys.argv[1]; tag=sys.argv[2]
    n=int(sys.argv[3]) if len(sys.argv)>3 else 16
    Kf=float(sys.argv[4]) if len(sys.argv)>4 else 0.25
    K=max(2,round(n*Kf))
    dev="mps" if torch.backends.mps.is_available() else "cpu"
    m,tok,H,KV,D,nL=capture(model_id,dev)
    layers=sorted(set([1, nL//4, nL//2, 3*nL//4, nL-2]))
    g=H//KV
    subs=list(itertools.combinations(range(n),K))
    masks=np.zeros((len(subs),n),dtype=np.float32)
    for i,s in enumerate(subs): masks[i,list(s)]=1.0
    rng=np.random.default_rng(0)
    rows=[]
    for pi,prompt in enumerate(PROMPTS):
        ids=tok(prompt,return_tensors="pt").input_ids.to(dev)
        if ids.shape[1] < n+1: continue
        vcap={}
        hs=[m.model.layers[L].self_attn.v_proj.register_forward_hook(
              (lambda L: lambda mod,i,o: vcap.__setitem__(L,o.detach()))(L)) for L in layers]
        with torch.no_grad(): out=m(ids,output_attentions=True)
        for h in hs: h.remove()
        qi=n-1                                   # query attends to tokens 0..n-1 (n candidates)
        for L in layers:
            attn=out.attentions[L][0]            # [H,q,k]
            Vful=vcap[L][0].reshape(-1,KV,D).cpu().numpy()
            for hh in range(H):
                w=attn[hh,qi,:n].cpu().numpy().astype(np.float64); w=w/w.sum()
                V=Vful[:n, hh//g, :].astype(np.float64)
                o_full=(w[:,None]*V).sum(0)
                vnorm=np.linalg.norm(V,axis=1)
                mA=topk_mask(w,K,n); mB=topk_mask(w*vnorm,K,n)
                errs=err_subsets(w,V,o_full,masks,renorm=True)          # RENORMALIZED (deployed) objective
                errC=errs.min()
                errA=err_subsets(w,V,o_full,mA[None],renorm=True)[0]; errB=err_subsets(w,V,o_full,mB[None],renorm=True)[0]
                errs_nr=err_subsets(w,V,o_full,masks,renorm=False)      # NON-renormalized (masked-sum) objective
                errC_nr=errs_nr.min()
                errA_nr=err_subsets(w,V,o_full,mA[None],renorm=False)[0]; errB_nr=err_subsets(w,V,o_full,mB[None],renorm=False)[0]
                mD=np.zeros(n); mD[0]=1; mD[max(1,n-(K-1)):]=1; mD=mD[:n]  # sink+recent
                errD=err_subsets(w,V,o_full,mD[None])[0]
                ridx=rng.integers(0,len(subs),20); errE=float(errs[ridx].mean())
                # sink diagnostic: rank of token0 by mass and by contribution
                mass_rank=int((w> w[0]).sum())            # 0 = top by mass
                contrib=w*vnorm; contrib_rank=int((contrib> contrib[0]).sum())
                rows.append({"L":L,"h":hh,"p":pi,"errA":float(errA),"errB":float(errB),"errC":float(errC),
                    "errD":float(errD),"errE":errE,"cv_vnorm":float(vnorm.std()/vnorm.mean()),
                    "sink_mass_rank":mass_rank,"sink_contrib_rank":contrib_rank,"median_contrib":float(np.median(contrib)),"sink_contrib":float(contrib[0]),"errA_nr":float(errA_nr),"errB_nr":float(errB_nr),"errC_nr":float(errC_nr)})
    # aggregate
    A=np.array([r["errA"] for r in rows]); B=np.array([r["errB"] for r in rows]); Cc=np.array([r["errC"] for r in rows])
    D_=np.array([r["errD"] for r in rows]); E=np.array([r["errE"] for r in rows])
    red=1-B.mean()/A.mean()                                   # P1: fractional reduction B vs A
    gapA=(A-Cc).mean(); gapB=(B-Cc).mean()
    # bootstrap CI on reduction
    boot=[]; rngb=np.random.default_rng(1)
    for _ in range(2000):
        idx=rngb.integers(0,len(A),len(A)); boot.append(1-B[idx].mean()/A[idx].mean())
    ci=[float(np.percentile(boot,2.5)),float(np.percentile(boot,97.5))]
    res={"tag":tag,"model":model_id,"n":n,"K":K,"Kfrac":Kf,"n_cells":len(rows),
         "meanerr":{"A_mass":float(A.mean()),"B_valnorm":float(B.mean()),"C_optimal":float(Cc.mean()),
                    "D_streamingllm":float(D_.mean()),"E_random":float(E.mean())},
         "P1_reduction_B_vs_A":float(red),"P1_ci95":ci,"P1_ge15pct":bool(red>=0.15),
         "P2_gapB_over_gapA":float(gapB/gapA) if gapA>0 else None,"P2_lt_half":(bool(gapB/gapA<0.5) if gapA>0 else None),
         "A_to_C_gap":float(gapA),"B_to_C_gap":float(gapB),
         "sink_top3_by_mass_frac":float(np.mean([r["sink_mass_rank"]<3 for r in rows])),
         "sink_below_median_contrib_frac":float(np.mean([r["sink_contrib"]<r["median_contrib"] for r in rows])),
         "nonrenorm":{"A_mass":float(np.mean([r["errA_nr"] for r in rows])),"B_valnorm":float(np.mean([r["errB_nr"] for r in rows])),
                      "C_optimal":float(np.mean([r["errC_nr"] for r in rows])),
                      "reduction_B_vs_A":float(1-np.mean([r["errB_nr"] for r in rows])/np.mean([r["errA_nr"] for r in rows]))}}
    json.dump({"summary":res,"rows":rows},open(f"results/oracle_{tag}.json","w"),default=float)
    print(json.dumps(res,indent=2))

if __name__=="__main__": main()
