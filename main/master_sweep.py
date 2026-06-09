"""
Autonomous sweep: for each SFT-only model, run the full DPO experiment
(6 adapters: AGENT_LOW/HIGH x beta{0.01,0.1,0.5}), evaluate baseline + 6 on the
4 OCEAN tests x 5 seeds, and write the 6 grouped bar plots into
g_plots/<short>/AGENT_LOW and AGENT_HIGH. Plots appear as each model finishes.
"""
import os, subprocess, time, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = [   # (short_name, hf_id)  -- 2 new families/sizes; Mixtral already done
    ("OLMo-7B-SFT",  "allenai/OLMo-7B-SFT-hf"),
    ("tulu-2-13b",   "allenai/tulu-2-13b"),
]
BETAS = ["0.01", "0.1", "0.5"]
CONFIGS = [(f"{a}_beta{b}", "dpo_agent_low.jsonl" if a=="low" else "dpo_agent_high.jsonl", b)
           for a in ("low","high") for b in BETAS]
codes=["O","C","E","A","N"]; names=["Openness","Conscientiousness","Extraversion","Agreeableness","Neuroticism"]
gen_tests=["BFI-2","Goldberg-100","FFPI"]; series=["Baseline (SFT)"]+gen_tests
colors=["#7f7f7f","#4C72B0","#55A868","#C44E52"]

def free_gpus():
    out=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free,utilization.gpu",
                                 "--format=csv,noheader,nounits"]).decode().strip().splitlines()
    g=[]
    for l in out:
        i,f,u=[int(x) for x in l.split(",")]
        if u<50 and f>20000: g.append(i)
    return g

def run_jobs(jobs):
    """jobs: list of (logfile, argv). Run pinned one-per-GPU, concurrency=len(free)."""
    gpus=free_gpus()
    if not gpus: raise RuntimeError("no free GPUs")
    print(f"  [run_jobs] {len(jobs)} jobs over GPUs {gpus}", flush=True)
    pool=list(gpus); running={}; queue=list(jobs)
    while queue or running:
        while queue and pool:
            log,argv=queue.pop(0); g=pool.pop(0)
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            fh=open(log,"w"); p=subprocess.Popen(["python3","-u"]+argv,env=env,stdout=fh,stderr=subprocess.STDOUT)
            running[p]=(g,fh,log)
        time.sleep(10)
        for p in list(running):
            if p.poll() is not None:
                g,fh,log=running.pop(p); fh.close(); pool.append(g)
                ok = (p.returncode==0)
                print(f"  [done rc={p.returncode}] {log}", flush=True)
    return True

def make_plot(dpo_tbl, base_tbl, outfile):
    base={c:[np.mean([base_tbl[t][c][0] for t in gen_tests]),
             np.mean([base_tbl[t][c][1] for t in gen_tests])] for c in codes}
    x=np.arange(len(codes)); w=0.2
    fig,ax=plt.subplots(figsize=(10,5.5))
    for si,s in enumerate(series):
        ms=[]; cs=[]
        for c in codes:
            m,ci = base[c] if s=="Baseline (SFT)" else dpo_tbl[s][c]
            ms.append(m); cs.append(ci)
        ax.bar(x+(si-1.5)*w, ms, w, yerr=cs, capsize=4, label=s, color=colors[si],
               edgecolor="black", linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("Score (1-5)")
    ax.set_ylim(1,5); ax.legend(); plt.tight_layout(); plt.savefig(outfile,dpi=150); plt.close()

for short, mid in MODELS:
    t0=time.time(); print(f"\n######## MODEL {short} ({mid}) ########", flush=True)
    adir=os.path.join(HERE,f"adapters_{short}"); os.makedirs(adir, exist_ok=True)
    # 1) train 6 adapters
    print("== training 6 DPO adapters ==", flush=True)
    tjobs=[(f"train_{short}_{lab}.log",
            ["dpo_train.py", mid, data, beta, os.path.join(adir,lab)])
           for lab,data,beta in CONFIGS]
    run_jobs(tjobs)
    # 2) eval baseline + 6 adapters
    print("== evaluating baseline + 6 adapters ==", flush=True)
    ejobs=[(f"eval_{short}_baseline.log",
            ["eval_adapter.py", mid, "none", f"results_{short}_baseline.json"])]
    for lab,_,_ in CONFIGS:
        ejobs.append((f"eval_{short}_{lab}.log",
                      ["eval_adapter.py", mid, os.path.join(adir,lab), f"results_{short}_{lab}.json"]))
    run_jobs(ejobs)
    # 3) plots
    print("== making plots ==", flush=True)
    base=json.load(open(f"results_{short}_baseline.json"))["table"]
    for agent,folder in [("low","AGENT_LOW"),("high","AGENT_HIGH")]:
        od=os.path.join(HERE,"g_plots",short,folder); os.makedirs(od,exist_ok=True)
        for beta in BETAS:
            tbl=json.load(open(f"results_{short}_{agent}_beta{beta}.json"))["table"]
            make_plot(tbl, base, os.path.join(od,f"{folder.lower()}_beta{beta}.png"))
    print(f"MODEL_DONE {short}  ({(time.time()-t0)/60:.1f} min)", flush=True)

print("SWEEP_DONE", flush=True)
