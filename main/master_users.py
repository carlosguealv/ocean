"""
Personalized sweep: for each of the 20 random users, run the same DPO-across-beta
pipeline on all 6 SFT models, and save plots in
  g_plots/<family>/<model>/user_<id>/user_<id>_beta<beta>.png
(alongside the existing AGENT_LOW / AGENT_HIGH folders).
360 DPO fine-tunes + 360 evals. Resumable (skips done). Uses all free GPUs.
"""
import os, subprocess, time, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE=os.path.dirname(os.path.abspath(__file__))
ADAP_ROOT="/mnt/ssd3/user_adapters"      # keep adapters off the tiny / disk
os.makedirs(ADAP_ROOT, exist_ok=True)
MODELS=[
 ("Tulu-2","tulu-2-7b","allenai/tulu-2-7b"),
 ("Tulu-2","tulu-2-13b","allenai/tulu-2-13b"),
 ("Vicuna","vicuna-7b-v1.5","lmsys/vicuna-7b-v1.5"),
 ("Vicuna","vicuna-13b-v1.5","lmsys/vicuna-13b-v1.5"),
 ("WizardLM","wizardLM-7B","TheBloke/wizardLM-7B-HF"),
 ("WizardLM","WizardLM-13B-V1.2","WizardLMTeam/WizardLM-13B-V1.2"),
]
BETAS=["0.01","0.1","0.5"]
USERS=json.load(open("user_ids.json"))
# each DPO'd user's ACTUAL OCEAN scores on the 1-5 scale (sums /60), for dashed ref lines
import pandas as _pd
_resp=_pd.read_csv("ipip300_responses_and_scores.csv"); _resp["case_id"]=_resp["case_id"].astype(str)
_SC={"O":"Openness_score","C":"Conscientiousness_score","E":"Extraversion_score",
     "A":"Agreeableness_score","N":"Neuroticism_score"}
USER_SCORES={int(uid):{c:float(_resp.loc[_resp.case_id==str(uid),col].iloc[0])/60.0
                       for c,col in _SC.items()} for uid in USERS}
codes=["O","C","E","A","N"]; names=["Openness","Conscientiousness","Extraversion","Agreeableness","Neuroticism"]
gen_tests=["BFI-2","Goldberg-100","FFPI"]; series=["Baseline (SFT)"]+gen_tests
colors=["#7f7f7f","#4C72B0","#55A868","#C44E52"]

def free_gpus():
    out=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free,utilization.gpu",
                                 "--format=csv,noheader,nounits"]).decode().strip().splitlines()
    return [int(l.split(",")[0]) for l in out
            if int(l.split(",")[1])>20000 and int(l.split(",")[2])<50]

def run_jobs(jobs):
    if not jobs: return
    gpus=free_gpus()
    while not gpus: time.sleep(30); gpus=free_gpus()
    print(f"  [run_jobs] {len(jobs)} jobs / GPUs {gpus}", flush=True)
    pool=list(gpus); running={}; q=list(jobs)
    while q or running:
        gpus=free_gpus()                       # refresh: pick up GPUs others freed
        for g in gpus:
            if g not in pool and g not in [v[0] for v in running.values()]: pool.append(g)
        while q and pool:
            log,argv=q.pop(0); g=pool.pop(0)
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            fh=open(log,"w"); p=subprocess.Popen(["python3","-u"]+argv,env=env,stdout=fh,stderr=subprocess.STDOUT)
            running[p]=(g,fh,log)
        time.sleep(10)
        for p in list(running):
            if p.poll() is not None:
                g,fh,lg=running.pop(p); fh.close()
                if g not in pool: pool.append(g)

def make_plot(dpo_tbl, base_tbl, outfile, user_scores=None):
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
    if user_scores:   # dashed line per component = the DPO'd user's actual OCEAN score
        for i,c in enumerate(codes):
            ax.plot([i-0.42, i+0.42], [user_scores[c]]*2, ls="--", color="black", lw=1.8,
                    label=("DPO'd user actual" if i==0 else None))
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("Score (1-5)")
    ax.set_ylim(1,5); ax.legend(); plt.tight_layout(); plt.savefig(outfile,dpi=150); plt.close()

for family, short, mid in MODELS:
    t0=time.time(); print(f"\n######## {family}/{short} : 20 users x 3 beta ########", flush=True)
    adir=os.path.join(ADAP_ROOT, short); os.makedirs(adir, exist_ok=True)
    # 1) train
    tjobs=[]
    for uid in USERS:
        for beta in BETAS:
            lab=f"user_{uid}_beta{beta}"; out=os.path.join(adir,lab)
            if not os.path.exists(os.path.join(out,"adapter_config.json")):
                tjobs.append((f"tu_{short}_{lab}.log",
                              ["dpo_train.py", mid, f"user_dpo/dpo_user_{uid}.jsonl", beta, out]))
    print(f"== train {len(tjobs)} ==", flush=True); run_jobs(tjobs)
    # 2) eval (reuse the model's existing baseline)
    ejobs=[]
    for uid in USERS:
        for beta in BETAS:
            lab=f"user_{uid}_beta{beta}"; res=f"results_{short}_{lab}.json"
            if not os.path.exists(res):
                ejobs.append((f"eu_{short}_{lab}.log",
                              ["eval_adapter.py", mid, os.path.join(adir,lab), res]))
    print(f"== eval {len(ejobs)} ==", flush=True); run_jobs(ejobs)
    # 3) plots
    base=json.load(open(f"results_{short}_baseline.json"))["table"]
    for uid in USERS:
        od=os.path.join(HERE,"g_plots",family,short,f"user_{uid}"); os.makedirs(od,exist_ok=True)
        for beta in BETAS:
            res=f"results_{short}_user_{uid}_beta{beta}.json"
            if os.path.exists(res):
                make_plot(json.load(open(res))["table"], base,
                          os.path.join(od,f"user_{uid}_beta{beta}.png"),
                          user_scores=USER_SCORES[uid])
    print(f"MODEL_DONE {family}/{short} ({(time.time()-t0)/60:.1f} min)", flush=True)
print("USERS_SWEEP_DONE", flush=True)
