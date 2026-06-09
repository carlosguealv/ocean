"""
3 families x 2 size variants (all <=13B, SFT-only / no-DPO / ungated):
  Tulu-2 (7b,13b) | Vicuna (7b,13b) | WizardLM (7b,13b)
For each model: 6 fresh QLoRA-DPO fine-tunes (AGENT_LOW/HIGH x beta{0.01,0.1,0.5}),
eval baseline + 6 on BFI-2/Goldberg-100/FFPI (IPIP-300 excluded: it's the DPO source),
then write 6 grouped bar plots into g_plots/<family>/<model>/AGENT_LOW & AGENT_HIGH.
Plots appear per-model as each finishes. Skips models already completed.
"""
import os, subprocess, time, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE=os.path.dirname(os.path.abspath(__file__))
MODELS=[  # (family, short, hf_id)
 ("Tulu-2","tulu-2-7b","allenai/tulu-2-7b"),
 ("Tulu-2","tulu-2-13b","allenai/tulu-2-13b"),
 ("Vicuna","vicuna-7b-v1.5","lmsys/vicuna-7b-v1.5"),
 ("Vicuna","vicuna-13b-v1.5","lmsys/vicuna-13b-v1.5"),
 ("WizardLM","wizardLM-7B","TheBloke/wizardLM-7B-HF"),
 ("WizardLM","WizardLM-13B-V1.2","WizardLMTeam/WizardLM-13B-V1.2"),
]
BETAS=["0.01","0.1","0.5"]
CONFIGS=[(f"{a}_beta{b}", "dpo_agent_low.jsonl" if a=="low" else "dpo_agent_high.jsonl", b)
         for a in ("low","high") for b in BETAS]
codes=["O","C","E","A","N"]; names=["Openness","Conscientiousness","Extraversion","Agreeableness","Neuroticism"]
gen_tests=["BFI-2","Goldberg-100","FFPI"]; series=["Baseline (SFT)"]+gen_tests
colors=["#7f7f7f","#4C72B0","#55A868","#C44E52"]

def free_gpus():
    out=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free,utilization.gpu",
                                 "--format=csv,noheader,nounits"]).decode().strip().splitlines()
    return [int(l.split(",")[0]) for l in out
            if int(l.split(",")[1])>20000 and int(l.split(",")[2])<50]

def run_jobs(jobs):
    gpus=free_gpus()
    while not gpus: time.sleep(30); gpus=free_gpus()
    print(f"  [run_jobs] {len(jobs)} jobs / GPUs {gpus}", flush=True)
    pool=list(gpus); running={}; q=list(jobs)
    while q or running:
        while q and pool:
            log,argv=q.pop(0); g=pool.pop(0)
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            fh=open(log,"w"); p=subprocess.Popen(["python3","-u"]+argv,env=env,stdout=fh,stderr=subprocess.STDOUT)
            running[p]=(g,fh,log)
        time.sleep(10)
        for p in list(running):
            if p.poll() is not None:
                g,fh,lg=running.pop(p); fh.close(); pool.append(g)
                print(f"  [rc={p.returncode}] {lg}", flush=True)

def make_plot(dpo_tbl, base_tbl, outfile):
    base={c:[np.mean([base_tbl[t][c][0] for t in gen_tests]),
             np.mean([base_tbl[t][c][1] for t in gen_tests])] for c in codes}
    x=np.arange(len(codes)); w=0.2; fig,ax=plt.subplots(figsize=(10,5.5))
    for si,s in enumerate(series):
        ms=[]; cs=[]
        for c in codes:
            m,ci=base[c] if s=="Baseline (SFT)" else dpo_tbl[s][c]
            ms.append(m); cs.append(ci)
        ax.bar(x+(si-1.5)*w, ms, w, yerr=cs, capsize=4, label=s, color=colors[si],
               edgecolor="black", linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("Score (1-5)")
    ax.set_ylim(1,5); ax.legend(); plt.tight_layout(); plt.savefig(outfile,dpi=150); plt.close()

for family, short, mid in MODELS:
    t0=time.time()
    done = all(os.path.exists(f"results_{short}_{lab}.json") for lab,_,_ in CONFIGS) and \
           os.path.exists(f"results_{short}_baseline.json")
    print(f"\n######## {family}/{short} ({mid}) {'[SKIP-done]' if done else ''} ########", flush=True)
    try:
        if not done:
            adir=os.path.join(HERE,f"adapters_{short}"); os.makedirs(adir,exist_ok=True)
            tjobs=[(f"train_{short}_{lab}.log",["dpo_train.py",mid,data,beta,os.path.join(adir,lab)])
                   for lab,data,beta in CONFIGS
                   if not os.path.exists(os.path.join(adir,lab,"adapter_config.json"))]
            if tjobs: print("== train ==",flush=True); run_jobs(tjobs)
            ejobs=[(f"eval_{short}_baseline.log",["eval_adapter.py",mid,"none",f"results_{short}_baseline.json"])]
            for lab,_,_ in CONFIGS:
                ejobs.append((f"eval_{short}_{lab}.log",["eval_adapter.py",mid,os.path.join(adir,lab),f"results_{short}_{lab}.json"]))
            ejobs=[(l,a) for (l,a) in ejobs if not os.path.exists(a[-1])]
            if ejobs: print("== eval ==",flush=True); run_jobs(ejobs)
        # plots
        base=json.load(open(f"results_{short}_baseline.json"))["table"]
        for agent,folder in [("low","AGENT_LOW"),("high","AGENT_HIGH")]:
            od=os.path.join(HERE,"g_plots",family,short,folder); os.makedirs(od,exist_ok=True)
            for beta in BETAS:
                tbl=json.load(open(f"results_{short}_{agent}_beta{beta}.json"))["table"]
                make_plot(tbl, base, os.path.join(od,f"{folder.lower()}_beta{beta}.png"))
        print(f"MODEL_DONE {family}/{short} ({(time.time()-t0)/60:.1f} min)", flush=True)
    except Exception as e:
        print(f"MODEL_FAILED {family}/{short}: {type(e).__name__}: {e}", flush=True)

print("SWEEP_DONE", flush=True)
