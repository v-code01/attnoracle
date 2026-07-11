#!/usr/bin/env python3
"""P5: does L2 attention-output reconstruction error track DOWNSTREAM next-token KL? For a chosen
layer, replace the last query's per-head attention output with each method's renormalized K-subset
reconstruction, run the rest of the model, and measure next-token logit-KL vs the unmodified model."""
import sys, json, itertools
import numpy as np, torch
sys.path.insert(0,"src")
from oracle import capture, err_subsets, topk_mask, PROMPTS

def run():
    model_id="Qwen/Qwen2.5-1.5B-Instruct"; n=16; K=4
    dev="mps" if torch.backends.mps.is_available() else "cpu"
    m,tok,H,KV,D,nL=capture(model_id,dev); g=H//KV
    layers=[nL//4, nL//2, 3*nL//4]
    rows=[]
    for pi,prompt in enumerate(PROMPTS):
        ids=tok(prompt,return_tensors="pt").input_ids.to(dev)
        if ids.shape[1] < n+1: continue
        ids=ids[:, :n]                                # query = last of n tokens
        base=torch.log_softmax(m(ids).logits[0,-1].float(),-1)  # full-cache next-token logprobs
        for L in layers:
            vcap={}
            hk=m.model.layers[L].self_attn.v_proj.register_forward_hook(lambda mod,i,o: vcap.__setitem__('v',o.detach()))
            with torch.no_grad(): out=m(ids,output_attentions=True)
            hk.remove()
            attn=out.attentions[L][0]; Vful=vcap['v'][0].reshape(-1,KV,D).cpu().numpy()
            # build per-head replacement attention output for the last query under each method
            def recon(method):
                rep=np.zeros((H,D))
                for hh in range(H):
                    w=attn[hh,n-1,:n].cpu().numpy().astype(np.float64); w=w/w.sum()
                    V=Vful[:n,hh//g,:].astype(np.float64); vnorm=np.linalg.norm(V,axis=1); o_full=(w[:,None]*V).sum(0)
                    if method=="full": rep[hh]=o_full; continue
                    if method=="A": mask=topk_mask(w,K,n)
                    elif method=="B": mask=topk_mask(w*vnorm,K,n)
                    elif method=="D": mm=np.zeros(n); mm[0]=1; mm[max(1,n-(K-1)):]=1; mask=mm[:n]
                    num=(mask[:,None]*w[:,None]*V).sum(0); den=(mask*w).sum(); rep[hh]=num/den
                return torch.tensor(rep,dtype=torch.float32,device=dev).reshape(-1)   # [H*D]
            reps={mth:recon(mth) for mth in ["full","A","B","D"]}
            # hook o_proj input to overwrite last-token attention output, measure next-token KL
            def kl_for(mth):
                def pre(mod,inp):
                    x=inp[0].clone(); x[0,-1,:]=reps[mth]; return (x,)
                h=m.model.layers[L].self_attn.o_proj.register_forward_pre_hook(pre)
                with torch.no_grad(): lp=torch.log_softmax(m(ids).logits[0,-1].float(),-1)
                h.remove()
                return float((base.exp()*(base-lp)).sum().cpu())
            klf=kl_for("full")  # sanity: replacing with full recon -> ~0 KL
            rows.append({"L":L,"p":pi,"kl_full_sanity":klf,"kl_A":kl_for("A"),"kl_B":kl_for("B"),"kl_D":kl_for("D")})
    A=np.array([r["kl_A"] for r in rows]); B=np.array([r["kl_B"] for r in rows]); Dd=np.array([r["kl_D"] for r in rows])
    # P5 pre-registered test: Spearman between per-cell L2 recon error and downstream KL, pooled over methods+cells
    import json as _j
    orc={t:_j.load(open(f"results/oracle_{t}.json")) for t in ["1.5b_n16_k25"]}["1.5b_n16_k25"]["rows"]
    l2={(r["L"],r["p"]):r for r in orc}
    xs=[]; ys=[]
    for r in rows:
        key=(r["L"],r["p"])
        if key in l2:
            for m_ in ["A","B","D"]:
                xs.append(l2[key][f"err{m_}"]); ys.append(r[f"kl_{m_}"])
    def spear(a,b):
        a=np.asarray(a);b=np.asarray(b);ra=a.argsort().argsort().astype(float);rb=b.argsort().argsort().astype(float)
        ra-=ra.mean();rb-=rb.mean();return float((ra*rb).sum()/(np.sqrt((ra**2).sum()*(rb**2).sum())+1e-12))
    rho=spear(xs,ys) if xs else 0.0
    san=np.array([r["kl_full_sanity"] for r in rows])
    res={"n_cells":len(rows),"kl_full_sanity_max":float(san.max()),
         "mean_kl":{"A_mass":float(A.mean()),"B_valnorm":float(B.mean()),"D_streamingllm":float(Dd.mean())},
         "downstream_B_vs_A_pct":float(100*(1-B.mean()/A.mean())),
         "mass_beats_valnorm_downstream":bool(A.mean()<B.mean()),
         "L2_ranking_tracks_downstream":bool(A.mean()<B.mean()<Dd.mean()),
         "P5_spearman_L2_vs_KL":rho,"P5_rho_gt0.7":bool(rho>0.7),"n_paired":len(xs)}
    json.dump({"summary":res,"rows":rows},open("results/downstream.json","w"),default=float)
    print(json.dumps(res,indent=2))

if __name__=="__main__": run()
