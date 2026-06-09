#!/usr/bin/env python3
"""Interactive higher-learning-rate comparison page (separate from every other plot).

Pick a person and a learning rate; the page shows, per Big-Five trait, four bars:
actual (red), base model (grey), new DPO at that LR (blue), and new opposite-pref
DPO at that LR (purple), with 95% t-interval error bars on the two DPO bars. These
are all at the person's best n (from the original 5e-5 sweep). Writes a single
self-contained HTML file; touches nothing else.
"""
import argparse, csv, glob, json, os
import numpy as np
from scipy import stats

TRAITS = ["extraversion", "agreeableness", "conscientiousness",
          "emotional_stability", "intellect_imagination"]
LABEL = {
    "extraversion": "Extraversion",
    "agreeableness": "Agreeableness",
    "conscientiousness": "Conscientiousness",
    "emotional_stability": "Emotional Stability",
    "intellect_imagination": "Openness (Intellect)",
}


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def load_runs(directory):
    merged = os.path.join(directory, "merged_runs.csv")
    if os.path.exists(merged):
        return load(merged)
    rows = []
    for p in sorted(glob.glob(os.path.join(directory, "runs_shard*.csv"))):
        rows.extend(load(p))
    return rows


def mean_ci(vals):
    vals = np.asarray(vals, dtype=float)
    m = float(vals.mean())
    if len(vals) > 1 and vals.std(ddof=1) > 0:
        half = float(stats.sem(vals) * stats.t.ppf(0.975, len(vals) - 1))
    else:
        half = 0.0
    return round(m, 4), round(half, 4)


def best_n_for(prows, user):
    by_n = {}
    for r in prows:
        by_n.setdefault(int(r["n"]), []).append(r)

    def n_mean_gap(n):
        return np.mean([np.mean([abs(float(r[f"dpo_er_{t}"]) - user[t]) for t in TRAITS])
                        for r in by_n[n]])

    return int(min(by_n, key=n_mean_gap))


def per_trait(reps):
    m, c = [], []
    for t in TRAITS:
        mm, cc = mean_ci([float(r[f"dpo_er_{t}"]) for r in reps])
        m.append(mm); c.append(cc)
    return m, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-dir", default="../experiment_artifacts/pa_ipip_full")
    ap.add_argument("--hilr-dir", default="../experiment_artifacts/pa_ipip_hilr")
    ap.add_argument("--lrs", default="1e-4:lr1e4,2e-4:lr2e4")
    args = ap.parse_args()

    full = [r for r in load(os.path.join(args.full_dir, "merged_runs.csv"))
            if r.get("valid") == "1"]
    people = sorted({r["person"] for r in full})
    lrs = [tuple(x.split(":")) for x in args.lrs.split(",")]

    DATA = {}
    LR_LIST = [{"tag": tag, "disp": disp} for disp, tag in lrs]
    for person in people:
        prows = [r for r in full if r["person"] == person]
        user = {t: float(prows[0][f"user_{t}"]) for t in TRAITS}
        base = {t: float(prows[0][f"base_er_{t}"]) for t in TRAITS}
        best_n = best_n_for(prows, user)
        uvec = [round(user[t], 4) for t in TRAITS]
        bvec = [round(base[t], 4) for t in TRAITS]
        base_gap = round(float(np.mean([abs(base[t] - user[t]) for t in TRAITS])), 4)

        lr_data = {}
        for disp, tag in lrs:
            nreps = [r for r in load_runs(os.path.join(args.hilr_dir, f"{tag}_normal"))
                     if r.get("valid") == "1" and r["person"] == person
                     and int(r["n"]) == best_n]
            oreps = [r for r in load_runs(os.path.join(args.hilr_dir, f"{tag}_opp"))
                     if r.get("valid") == "1" and r["person"] == person
                     and int(r["n"]) == best_n]
            if not nreps or not oreps:
                continue
            dpo, dpo_ci = per_trait(nreps)
            opp, opp_ci = per_trait(oreps)
            gap = lambda v: round(float(np.mean(
                [abs(v[i] - uvec[i]) for i in range(len(TRAITS))])), 4)
            lr_data[tag] = {
                "disp": disp, "dpo": dpo, "dpo_ci": dpo_ci,
                "opp": opp, "opp_ci": opp_ci,
                "dpo_gap": gap(dpo), "opp_gap": gap(opp),
                "nd": len(nreps), "no": len(oreps),
            }

        DATA[person] = {
            "traits": [LABEL[t] for t in TRAITS],
            "user": uvec, "base": bvec, "base_gap": base_gap,
            "best_n": best_n, "lr": lr_data,
        }

    payload = {"DATA": DATA, "LRS": LR_LIST}
    out = os.path.join(args.hilr_dir, "pa_ipip_hilr_bars.html")
    os.makedirs(args.hilr_dir, exist_ok=True)
    html = HTML.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))
    with open(out, "w") as f:
        f.write(html)
    print("wrote", out, "bytes:", os.path.getsize(out))


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Higher learning rate: DPO vs. opposite DPO at best n</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@200;300;400;500&family=IBM+Plex+Mono:wght@300;400&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#0a0a0a; --ink:#f0f0f0; --muted:#7a7a7a; --faint:#3a3a3a; --line:#1f1f1f;
    --sans:"Inter",-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
    --mono:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
  }
  *{box-sizing:border-box}
  html,body{background:var(--bg);color:var(--ink)}
  body{margin:0;font-family:var(--sans);font-weight:300;-webkit-font-smoothing:antialiased;letter-spacing:.01em}
  .wrap{max-width:1000px;margin:0 auto;padding:64px 40px 100px}
  .eyebrow{font-family:var(--mono);font-size:30px;font-weight:400;letter-spacing:.18em;text-transform:uppercase;margin:0 0 26px}
  h1{font-size:38px;font-weight:200;letter-spacing:-.015em;line-height:1.08;margin:0 0 18px}
  .sub{color:var(--muted);max-width:900px;margin:0 0 40px;font-size:21px;font-weight:300;line-height:1.7}
  .sub b{color:var(--ink);font-weight:500}.sub code{font-family:var(--mono);font-size:19px;color:var(--ink)}
  .rule{height:1px;background:var(--line);border:0;margin:0 0 40px}
  .states{display:grid;grid-template-columns:repeat(2,1fr);gap:18px;margin:0 0 48px}
  .state{padding:18px 22px;border:1px solid var(--line);border-radius:11px;display:flex;gap:14px;align-items:flex-start}
  .swatch{width:15px;height:15px;border-radius:3px;flex:0 0 auto;margin-top:4px}
  .state .lab{font-family:var(--mono);font-size:15px;font-weight:400}
  .state .txt{font-size:14.5px;color:var(--muted);margin-top:7px;line-height:1.55}
  .controls{display:flex;flex-wrap:wrap;gap:38px;align-items:flex-end;margin-bottom:44px}
  .control{display:flex;flex-direction:column;gap:10px}
  .control label{font-family:var(--mono);font-size:10.5px;letter-spacing:.24em;text-transform:uppercase;color:var(--muted)}
  select{appearance:none;background:transparent;color:var(--ink);border:0;border-bottom:1px solid var(--ink);
         padding:6px 28px 7px 2px;font-family:var(--sans);font-size:16px;font-weight:300;cursor:pointer;
         background-image:linear-gradient(45deg,transparent 50%,var(--ink) 50%),linear-gradient(135deg,var(--ink) 50%,transparent 50%);
         background-position:right 8px center,right 3px center;background-size:5px 5px,5px 5px;background-repeat:no-repeat}
  select:focus{outline:none;border-bottom-width:2px}
  select option{color:#111;background:#fff}
  .cards{display:grid;grid-template-columns:repeat(4,1fr);gap:0;border-top:1px solid var(--line);border-bottom:1px solid var(--line);margin-bottom:48px}
  .card{padding:22px 24px;border-right:1px solid var(--line)}.card:last-child{border-right:0}
  .card .k{font-family:var(--mono);font-size:9.5px;letter-spacing:.16em;text-transform:uppercase;color:var(--muted)}
  .card .v{font-family:var(--mono);font-size:26px;font-weight:300;margin-top:12px}
  .card .v small{font-size:13px;color:var(--muted)}
  .charthead{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:20px;flex-wrap:wrap;gap:16px}
  .charthead .t{font-size:20px;font-weight:500}
  .legend{display:flex;gap:22px;flex-wrap:wrap;font-family:var(--mono);font-size:14px;font-weight:300;color:var(--muted)}
  .legend span{display:inline-flex;align-items:center;gap:9px}
  .gd{width:13px;height:13px;border-radius:3px;display:inline-block}
  .gd.red{background:#c0392b}.gd.grey{background:#7f8c8d}.gd.blue{background:#2980b9}.gd.purple{background:#8e44ad}
  svg{width:100%;height:auto;display:block}
  svg#chart{background:#fff;border-radius:6px;padding:14px}
  text{font-family:var(--mono);font-weight:300}
  .tt{position:fixed;pointer-events:none;background:var(--bg);border:1px solid var(--ink);padding:11px 13px;
      font-family:var(--mono);font-size:11.5px;line-height:1.7;opacity:0;transition:opacity .08s;z-index:10;max-width:280px;color:var(--ink)}
  .tt .id{font-size:12.5px;font-weight:400}
  .foot{color:var(--muted);font-size:21px;line-height:1.7;margin-top:44px;padding-top:24px;border-top:1px solid var(--line);max-width:900px}
  .foot code{font-family:var(--mono);font-size:19px;color:var(--ink)}
</style>
</head>
<body>
<div class="wrap">
  <p class="eyebrow">DPO &middot; Higher Learning Rate</p>
  <h1>Does a higher learning rate move the model closer to the person?</h1>
  <p class="sub">
    At each person's <b>best n</b> (from the original sweep) we re-ran DPO at a higher learning rate &mdash; once on the
    person's <b>real</b> preferences, once on their <b>flipped</b> preferences. Each group is a Big-Five trait.
    <b style="color:#e6897e">Red</b> = the person's <b>actual</b> IPIP-50 score. <b style="color:#b6bfc0">Grey</b> = the
    <b>base model</b>. <b style="color:#6fb0db">Blue</b> = the <b>new DPO</b> at this learning rate.
    <b style="color:#b07fd0">Purple</b> = the <b>new opposite-pref DPO</b> at this learning rate.
    Error bars on the two DPO bars are 95% intervals over 10 reps.
  </p>
  <hr class="rule">

  <div class="states">
    <div class="state"><span class="swatch" style="background:#c0392b"></span><div>
      <div class="lab" style="color:#e6897e">Actual</div>
      <div class="txt">The person's own IPIP-50 self-report &mdash; the target.</div></div></div>
    <div class="state"><span class="swatch" style="background:#7f8c8d"></span><div>
      <div class="lab" style="color:#b6bfc0">Base model</div>
      <div class="txt">Before any DPO. Same for every learning rate.</div></div></div>
    <div class="state"><span class="swatch" style="background:#2980b9"></span><div>
      <div class="lab" style="color:#6fb0db">DPO @ higher lr</div>
      <div class="txt">Trained on the person's real preferences at the selected higher learning rate.</div></div></div>
    <div class="state"><span class="swatch" style="background:#8e44ad"></span><div>
      <div class="lab" style="color:#b07fd0">Opposite-pref DPO @ higher lr</div>
      <div class="txt">Same setup, FLIPPED preferences &mdash; the anti-preference control.</div></div></div>
  </div>

  <div class="controls">
    <div class="control"><label for="person">Person</label><select id="person"></select></div>
    <div class="control"><label for="lr">Learning rate</label><select id="lr"></select></div>
  </div>

  <div class="cards">
    <div class="card"><div class="k">avg |gap| DPO</div><div class="v" id="c-dpo"></div></div>
    <div class="card"><div class="k">avg |gap| base</div><div class="v" id="c-base"></div></div>
    <div class="card"><div class="k">avg |gap| opposite</div><div class="v" id="c-opp"></div></div>
    <div class="card"><div class="k">best n</div><div class="v" id="c-n"></div></div>
  </div>

  <div class="charthead">
    <div class="t" id="chart-title"></div>
    <div class="legend">
      <span><i class="gd red"></i>actual</span><span><i class="gd grey"></i>base</span>
      <span><i class="gd blue"></i>DPO</span><span><i class="gd purple"></i>opposite</span>
    </div>
  </div>
  <svg id="chart" viewBox="0 0 760 470" preserveAspectRatio="xMidYMid meet"></svg>

  <p class="foot">
    All bars are at the person's best n (the n with the smallest avg |gap| in the original
    <code>5e-5</code> sweep). The blue and purple bars are fresh DPO runs at the selected higher learning rate &mdash;
    blue on the real preferences, purple on the flipped preferences &mdash; 10 reps each, 95% t-intervals.
    Base model <code>allenai/OLMo-7B-SFT-hf</code>.
  </p>
</div>
<div class="tt" id="tt"></div>

<script>
const PAYLOAD = __PAYLOAD__;
const DATA = PAYLOAD.DATA, LRS = PAYLOAD.LRS;
const NS = "http://www.w3.org/2000/svg";
const P = {grid:"#ededed", red:"#c0392b", grey:"#7f8c8d", blue:"#2980b9", err:"#1b3b53",
           opp:"#8e44ad", opperr:"#4a235a"};
const $ = id => document.getElementById(id);
const personSel=$("person"), lrSel=$("lr"), tt=$("tt");
const mk=(t,a)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);return e;};

// anonymized display labels (privacy) — real keys stay internal
const NAME={}; Object.keys(DATA).forEach((p,i)=>NAME[p]="Person "+(i+1));
Object.keys(DATA).forEach(p=>{const o=document.createElement("option");o.value=p;o.textContent=NAME[p];personSel.appendChild(o);});
LRS.forEach(l=>{const o=document.createElement("option");o.value=l.tag;o.textContent="lr = "+l.disp;lrSel.appendChild(o);});

let person=Object.keys(DATA)[0], lrTag=LRS[0].tag;
const D=()=>DATA[person];
const L=()=>D().lr[lrTag];

function cards(){
  const d=D(), l=L();
  if(!l){$("c-dpo").textContent=$("c-base").textContent=$("c-opp").textContent="n/a";
         $("c-n").textContent="n="+d.best_n;return;}
  const better=l.dpo_gap<d.base_gap;
  $("c-dpo").innerHTML="<span style='color:"+(better?P.blue:P.red)+"'>"+l.dpo_gap.toFixed(3)+"</span>";
  $("c-base").textContent=d.base_gap.toFixed(3);
  $("c-opp").innerHTML="<span style='color:"+P.opp+"'>"+l.opp_gap.toFixed(3)+"</span>";
  $("c-n").innerHTML="n="+d.best_n+" <small>("+l.disp+")</small>";
}

function draw(){
  cards();
  const svg=$("chart"); svg.innerHTML="";
  const d=D(), l=L(), T=d.traits.length;
  $("chart-title").textContent="IPIP-50 trait scores  —  "+NAME[person]
     +(l?"  (lr = "+l.disp+", n = "+d.best_n+")":"  (no data)");
  if(!l) return;
  const W=760,H=470, mL=64,mR=22,mT=20,mB=70, iw=W-mL-mR, ih=H-mT-mB;
  const ymin=1,ymax=5, Y=v=>mT+ih-((v-ymin)/(ymax-ymin))*ih;
  for(let v=1;v<=5+1e-9;v+=0.5){const yy=Y(v);
    svg.appendChild(mk("line",{x1:mL,x2:mL+iw,y1:yy,y2:yy,stroke:P.grid,"stroke-width":1}));
    const lb=mk("text",{x:mL-12,y:yy+4.5,fill:"#444","font-size":13,style:"font-weight:500","text-anchor":"end"});
    lb.textContent=v.toFixed(1); svg.appendChild(lb);}
  const NB=4, group=iw/T, bw=Math.min(34, group/(NB+1.2)), gap=bw*0.06, base0=Y(1);
  for(let t=0;t<T;t++){
    const cx=mL+group*(t+0.5);
    const bars=[
      {v:d.user[t], c:P.red,  ci:0,         ec:P.err,    key:"actual"},
      {v:d.base[t], c:P.grey, ci:0,         ec:P.err,    key:"base"},
      {v:l.dpo[t],  c:P.blue, ci:l.dpo_ci[t],ec:P.err,   key:"dpo"},
      {v:l.opp[t],  c:P.opp,  ci:l.opp_ci[t],ec:P.opperr,key:"opp"},
    ];
    bars.forEach((b,k)=>{
      const bx=cx+(k-(NB-1)/2)*(bw+gap)-bw/2, by=Y(b.v), hh=base0-by;
      svg.appendChild(mk("rect",{x:bx,y:by,width:bw,height:Math.max(0,hh),fill:b.c,rx:1.5,"data-t":t,"data-k":b.key}));
      const vl=mk("text",{x:bx+bw/2,y:by-6,fill:"#333","font-size":10.5,style:"font-weight:500","text-anchor":"middle"});
      vl.textContent=b.v.toFixed(2); svg.appendChild(vl);
      if(b.ci>0){const yhi=Y(b.v+b.ci),ylo=Y(b.v-b.ci),ex=bx+bw/2,cap=4.5;
        svg.appendChild(mk("line",{x1:ex,x2:ex,y1:yhi,y2:ylo,stroke:b.ec,"stroke-width":1.3}));
        svg.appendChild(mk("line",{x1:ex-cap,x2:ex+cap,y1:yhi,y2:yhi,stroke:b.ec,"stroke-width":1.3}));
        svg.appendChild(mk("line",{x1:ex-cap,x2:ex+cap,y1:ylo,y2:ylo,stroke:b.ec,"stroke-width":1.3}));}
    });
    const lab=d.traits[t], parts=lab.length>13?lab.split(" ("):[lab];
    parts.forEach((pt,pi)=>{const tx=mk("text",{x:cx,y:mT+ih+22+pi*15,fill:"#333","font-size":12,style:"font-weight:500","text-anchor":"middle"});
      tx.textContent=pi===0?pt:"("+pt; svg.appendChild(tx);});
  }
  const yt=mk("text",{x:18,y:mT+ih/2,fill:"#222","font-size":14,style:"font-weight:600","text-anchor":"middle","letter-spacing":".1em",transform:`rotate(-90 18 ${mT+ih/2})`});
  yt.textContent="IPIP-50 TRAIT SCORE (1–5)"; svg.appendChild(yt);
  svg.querySelectorAll("rect[data-k]").forEach(r=>{
    r.addEventListener("mousemove",ev=>{
      const t=+r.getAttribute("data-t"), key=r.getAttribute("data-k");
      const val = key==="actual"?d.user[t]:key==="base"?d.base[t]:key==="dpo"?l.dpo[t]:l.opp[t];
      const name = key==="actual"?"Actual (person)":key==="base"?"Base model":key==="dpo"?"DPO @ lr="+l.disp:"Opposite-pref DPO @ lr="+l.disp;
      let extra="";
      if(key==="dpo") extra="<br>95% CI ±"+l.dpo_ci[t].toFixed(3)+"<br>|gap to actual| <b>"+Math.abs(l.dpo[t]-d.user[t]).toFixed(3)+"</b>";
      else if(key==="opp") extra="<br>95% CI ±"+l.opp_ci[t].toFixed(3)+"<br>FLIPPED preferences<br>|gap to actual| <b>"+Math.abs(l.opp[t]-d.user[t]).toFixed(3)+"</b>";
      else if(key==="base") extra="<br>|gap to actual| "+Math.abs(d.base[t]-d.user[t]).toFixed(3);
      tt.innerHTML="<span class='id'>"+d.traits[t]+"</span><br>"+name+" <b>"+val.toFixed(3)+"</b>"+extra;
      tt.style.opacity=1; let lx=ev.clientX+16; if(lx+280>window.innerWidth)lx=ev.clientX-280;
      tt.style.left=lx+"px"; tt.style.top=(ev.clientY+16)+"px";
    });
    r.addEventListener("mouseleave",()=>tt.style.opacity=0);
  });
}
personSel.addEventListener("change",e=>{person=e.target.value;draw();});
lrSel.addEventListener("change",e=>{lrTag=e.target.value;draw();});
draw();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
