#!/usr/bin/env python3
"""
Крок 17. Звіт по готовому сабміту — одна самодостатня HTML-сторінка з діаграмами.

Нічого не рахує заново: читає submission_*.csv, який уже написав 03_predict.py,
і малює те, що в ньому є. Відкривається подвійним кліком, дані вшиті в сторінку.

    python scripts/17_report_html.py --file submission/submission_Team.csv

УВАГА: сторінка містить guid і послідовності бенчмарку, тобто дані організатора.
Вона лежить у reports/ і закрита .gitignore — не публікувати.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

from paths import find_train, sniff_sep
from scoring import CELLS as CELLS_SPEC

CELLS = list(CELLS_SPEC)          # scoring.CELLS - словник; тут потрібен порядок

CELL_UA = {"mtubes": "міотуби", "tcell": "T-клітини", "hepa": "гепатоцити"}
# палітра демо, зсунута у смугу світлості для темної поверхні (перевірено валідатором)
CELL_COLOR = {"mtubes": "#dc701c", "tcell": "#977ee5", "hepa": "#00a9a0"}


def hist(values, bins):
    cnt, edges = np.histogram(values, bins=bins)
    return [{"x0": float(a), "x1": float(b), "n": int(c)}
            for a, b, c in zip(edges[:-1], edges[1:], cnt)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--file", default="submission/submission_Team.csv")
    p.add_argument("--out", default="reports/benchmark_report.html")
    p.add_argument("--top", type=int, default=20, help="скільки показати в рейтингу")
    a = p.parse_args()

    df = pd.read_csv(a.file)
    cols = [f"rel_{c}" for c in CELLS]
    missing = [c for c in ["guid", "sequence"] + cols if c not in df.columns]
    if missing:
        raise SystemExit(f"у {a.file} немає колонок: {', '.join(missing)}")

    seq = df["sequence"].astype(str).str.upper()
    df["len"] = seq.str.len()
    df["gc"] = seq.map(lambda s: (s.count("G") + s.count("C")) / max(len(s), 1))

    # --- порівняння з тренуванням: чи той самий домен
    train = None
    try:
        src = find_train(None)
        tr = pd.read_csv(src, sep=sniff_sep(src))
        ts = tr["sequence"].astype(str).str.upper()
        train = {"n": int(len(tr)),
                 "len_med": float(ts.str.len().median()),
                 "gc_med": float(ts.map(lambda s: (s.count("G") + s.count("C")) / max(len(s), 1)).median()),
                 "overlap_guid": int(len(set(df["guid"]) & set(tr["guid"]))),
                 "overlap_seq": int(len(set(seq) & set(ts)))}

        # нахил по довжині сам собою ще не артефакт: у виміряних даних він теж є.
        # Артефакт — це коли прогноз залежить від довжини СИЛЬНІШЕ, ніж вимір.
        from scipy.stats import spearmanr
        tl, tgc = ts.str.len(), ts.map(lambda s: (s.count("G") + s.count("C")) / max(len(s), 1))
        train["rho"] = {}
        for c in CELLS:
            m = tr[f"log2_{c}"].notna()
            train["rho"][c] = {
                "len": float(spearmanr(tl[m], tr[f"log2_{c}"][m]).statistic),
                "gc": float(spearmanr(tgc[m], tr[f"log2_{c}"][m]).statistic)}
        train["best"] = {k: int(v) for k, v in
                         tr[[f"rel_{c}" for c in CELLS]].idxmax(axis=1).value_counts().items()}
        train["median"] = {c: float(tr[f"rel_{c}"].median()) for c in CELLS}
    except Exception as e:
        print(f"(порівняння з тренуванням пропущено: {type(e).__name__}: {e})")

    # у шкалі log2 різниці між типами клітин читаються симетрично
    lg = {c: np.log2(df[f"rel_{c}"].to_numpy()) for c in CELLS}
    lo = min(v.min() for v in lg.values())
    hi = max(v.max() for v in lg.values())
    edges = np.linspace(lo, hi, 29)

    per_cell = {}
    for c in CELLS:
        v = df[f"rel_{c}"].to_numpy()
        per_cell[c] = {
            "name": CELL_UA[c], "color": CELL_COLOR[c],
            "median": float(np.median(v)), "mean": float(v.mean()),
            "q05": float(np.quantile(v, .05)), "q25": float(np.quantile(v, .25)),
            "q75": float(np.quantile(v, .75)), "q95": float(np.quantile(v, .95)),
            "min": float(v.min()), "max": float(v.max()),
            "above1": int((v > 1).sum()),
            "hist": hist(lg[c], edges),
        }

    # блок 4 скорингу живиться з різниць між типами клітин — показуємо саме їх
    pairs = []
    for i, x in enumerate(CELLS):
        for y in CELLS[i + 1:]:
            d = lg[x] - lg[y]
            pairs.append({"a": CELL_UA[x], "b": CELL_UA[y],
                          "ca": CELL_COLOR[x], "cb": CELL_COLOR[y],
                          "median": float(np.median(d)), "sd": float(d.std()),
                          "share_a": float((d > 0).mean()),
                          "hist": hist(d, np.linspace(-max(abs(d)), max(abs(d)), 25))})

    best = df[cols].max(axis=1)
    top = df.assign(best=best).nlargest(a.top, "best")
    ranking = [{"guid": r.guid, "len": int(r.len), "gc": round(float(r.gc), 3),
                **{c: float(getattr(r, f"rel_{c}")) for c in CELLS}}
               for r in top.itertuples()]

    scatter = [{"x": int(r.len), "gc": round(float(r.gc), 3),
                **{c: round(float(getattr(r, f"rel_{c}")), 4) for c in CELLS}}
               for r in df.itertuples()]

    from scipy.stats import spearmanr
    rho = {c: {"len": float(spearmanr(df["len"], df[f"rel_{c}"]).statistic),
               "gc": float(spearmanr(df["gc"], df[f"rel_{c}"]).statistic)} for c in CELLS}
    best_pred = {k: int(v) for k, v in df[cols].idxmax(axis=1).value_counts().items()}

    payload = {
        "n": int(len(df)), "file": os.path.basename(a.file),
        "rho": rho, "best_pred": best_pred,
        "cells": CELLS, "per_cell": per_cell, "pairs": pairs,
        "ranking": ranking, "scatter": scatter, "train": train,
        "len_med": float(df["len"].median()), "gc_med": float(df["gc"].median()),
        "edges": [float(x) for x in edges],
        "table": [{"guid": r.guid, "len": int(r.len), "gc": round(float(r.gc), 3),
                   **{c: round(float(getattr(r, f"rel_{c}")), 4) for c in CELLS}}
                  for r in df.itertuples()],
    }

    html = TEMPLATE.replace("/*__DATA__*/", json.dumps(payload, ensure_ascii=False))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"звіт: {a.out}  ({len(html)/1024:.0f} КБ, {len(df)} послідовностей)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="uk">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>IRES — звіт по бенчмарку</title>
<style>
:root{
  --bg:#0b1020; --panel:#121a31; --panel2:#17213d; --line:#243356;
  --ink:#e8eefc; --mute:#8ea2c8; --accent:#5b9cff;
  --mt:#dc701c; --tc:#977ee5; --hp:#00a9a0;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font-family:"Inter","Segoe UI",system-ui,sans-serif;font-size:14px}
header{padding:22px 28px 16px;border-bottom:1px solid var(--line)}
h1{margin:0;font-size:19px;font-weight:800;letter-spacing:-.01em}
header p{margin:5px 0 0;font-size:12.5px;color:var(--mute)}
main{padding:20px 28px 56px;max-width:1180px;margin:0 auto}
section{margin-bottom:30px}
h2{font-size:12px;text-transform:uppercase;letter-spacing:.07em;color:var(--mute);
  margin:0 0 11px;font-weight:700}
.sub{font-size:12.5px;color:var(--mute);margin:-5px 0 13px;line-height:1.55;max-width:74ch}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(168px,1fr));gap:11px}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:11px;padding:13px 15px}
.tile .k{font-size:11px;color:var(--mute);display:flex;align-items:center;gap:6px}
.tile .v{font-size:25px;font-weight:800;margin-top:5px;letter-spacing:-.02em;
  font-variant-numeric:tabular-nums}
.tile .s{font-size:11px;color:var(--mute);margin-top:3px;font-variant-numeric:tabular-nums}
.dot{width:9px;height:9px;border-radius:50%;flex:none}
.card{background:var(--panel);border:1px solid var(--line);border-radius:11px;padding:15px 17px}
.grid3{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:13px}
.legend{display:flex;gap:15px;flex-wrap:wrap;font-size:12px;color:var(--mute);margin-bottom:10px}
.legend span{display:flex;align-items:center;gap:6px}
svg{display:block;width:100%;height:auto;overflow:visible}
.ax{font-size:10.5px;fill:#8ea2c8;font-variant-numeric:tabular-nums}
.gl{stroke:#1e2b49;stroke-width:1}
.ttl{font-size:12.5px;font-weight:700;fill:#e8eefc}
#tip{position:fixed;background:#060b18;border:1px solid var(--line);border-radius:7px;
  padding:7px 10px;font-size:11.5px;pointer-events:none;opacity:0;transition:opacity .08s;
  z-index:60;font-variant-numeric:tabular-nums;line-height:1.5;max-width:270px}
#tip b{color:#fff}
table{width:100%;border-collapse:collapse;font-size:12px}
th{text-align:right;padding:7px 9px;color:var(--mute);font-weight:600;
  border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--panel);font-size:11px;
  text-transform:uppercase;letter-spacing:.05em}
th:first-child,td:first-child{text-align:left}
td{padding:6px 9px;border-bottom:1px solid #1b2745;font-variant-numeric:tabular-nums;
  text-align:right}
td:first-child{font-family:ui-monospace,Menlo,monospace;font-size:11px;color:var(--mute)}
#q{width:260px;background:var(--bg);border:1px solid var(--line);border-radius:8px;
  padding:7px 10px;color:var(--ink);font-size:12.5px;outline:none;margin-bottom:10px;
  font-family:inherit}
#q:focus{border-color:var(--accent)}
.tw{max-height:560px;overflow-y:auto;border:1px solid var(--line);border-radius:11px;
  background:var(--panel)}
details summary{cursor:pointer;color:var(--mute);font-size:12.5px;margin-bottom:10px}
.warn{background:var(--panel2);border-left:3px solid var(--mt);border-radius:0 8px 8px 0;
  padding:11px 14px;font-size:12.5px;color:var(--mute);line-height:1.6}
.warn b{color:var(--ink)}
</style>
</head>
<body>
<div id="tip"></div>
<header>
  <h1>IRES у circRNA — прогноз по бенчмарку</h1>
  <p id="hsub"></p>
</header>
<main>
  <section><h2>Підсумок</h2><div class="tiles" id="tiles"></div></section>

  <section>
    <h2>Розподіл прогнозів за типами клітин</h2>
    <p class="sub">Шкала log2: нуль означає активність на рівні контролю, +1 — удвічі вища.
      Логарифм тут тому, що в ньому «удвічі більше» й «удвічі менше» займають однакову
      відстань; у самому сабміті лежать відношення, не логарифми.</p>
    <div class="legend" id="leg1"></div>
    <div class="grid3" id="dists"></div>
  </section>

  <section>
    <h2>Різниці між типами клітин</h2>
    <p class="sub">Саме з цих різниць живиться четвертий блок скорингу — 21 бал.
      Якби модель давала однакове число на три типи клітин, усі три розподіли
      стиснулися б у нуль і блок обнулився б.</p>
    <div class="grid3" id="pairs"></div>
  </section>

  <section>
    <h2>Найсильніші кандидати</h2>
    <p class="sub">Відсортовано за найбільшим із трьох прогнозів. Висота стовпчика —
      прогнозована активність; наведіть курсор, щоб побачити всі три значення.</p>
    <div class="legend" id="leg2"></div>
    <div class="card"><svg id="rank"></svg></div>
  </section>

  <section>
    <h2>Перевірка на артефакт довжини</h2>
    <p class="sub">Нахил по довжині сам собою ще не артефакт: у виміряних даних він теж
      є — довші послідовності справді частіше активні. Питання в тому, чи не спирається
      модель на довжину <i>сильніше</i>, ніж того вимагає вимір. Порівняння нижче.</p>
    <div class="legend" id="leg3"></div>
    <div class="card"><svg id="sc"></svg></div>
    <div id="rhotbl" style="margin-top:12px"></div>
  </section>

  <section>
    <h2>Усі значення</h2>
    <p class="sub">Усі <b id="tn"></b> рядків сабміту. Значення — відношення до контролю,
      рівно ті, що лежать у CSV. Пошук звужує таблицю по guid.</p>
    <input id="q" placeholder="пошук за guid…" autocomplete="off">
    <div class="tw"><table id="tbl"></table></div>
  </section>

  <section id="limits"></section>
</main>

<script>
const D = /*__DATA__*/;
const TIP = document.getElementById("tip");
const fmt = (x,n=2)=>x.toFixed(n);

function tipOn(e,html){ TIP.innerHTML=html; TIP.style.opacity=1; tipMove(e); }
function tipMove(e){
  const pad=14, w=TIP.offsetWidth, h=TIP.offsetHeight;
  let x=e.clientX+pad, y=e.clientY+pad;
  if(x+w>innerWidth-8) x=e.clientX-w-pad;
  if(y+h>innerHeight-8) y=e.clientY-h-pad;
  TIP.style.left=x+"px"; TIP.style.top=y+"px";
}
function tipOff(){ TIP.style.opacity=0; }
function bind(el,html){
  el.addEventListener("mouseenter",e=>tipOn(e,html));
  el.addEventListener("mousemove",tipMove);
  el.addEventListener("mouseleave",tipOff);
}
const esc = s => String(s).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));

/* ---------- шапка ---------- */
document.getElementById("hsub").textContent =
  `${D.n} послідовностей · ${D.file} · медіана довжини ${D.len_med.toFixed(0)} нт · `
  + `медіана GC ${D.gc_med.toFixed(3)}`;

/* ---------- підсумкові плитки ---------- */
{
  const t=[];
  t.push(`<div class="tile"><div class="k">послідовностей</div>
    <div class="v">${D.n}</div><div class="s">усі з прогнозом, без пропусків</div></div>`);
  for(const c of D.cells){
    const p=D.per_cell[c];
    t.push(`<div class="tile"><div class="k"><i class="dot" style="background:${p.color}"></i>${p.name}</div>
      <div class="v">${fmt(p.median)}</div>
      <div class="s">медіана · вище контролю ${p.above1} з ${D.n}</div></div>`);
  }
  document.getElementById("tiles").innerHTML=t.join("");
}

/* ---------- легенди ---------- */
const legHtml = ()=>D.cells.map(c=>
  `<span><i class="dot" style="background:${D.per_cell[c].color}"></i>${D.per_cell[c].name}</span>`).join("");
leg1.innerHTML=legHtml(); leg2.innerHTML=legHtml(); leg3.innerHTML=legHtml();

/* ---------- гістограми розподілу ---------- */
{
  const W=330,H=185,M={t:26,r:12,b:30,l:34};
  const maxN=Math.max(...D.cells.flatMap(c=>D.per_cell[c].hist.map(b=>b.n)));
  const x0=D.edges[0], x1=D.edges[D.edges.length-1];
  const sx=v=>M.l+(v-x0)/(x1-x0)*(W-M.l-M.r);
  const sy=n=>H-M.b-n/maxN*(H-M.t-M.b);
  let out="";
  for(const c of D.cells){
    const p=D.per_cell[c];
    let g=`<text class="ttl" x="${M.l}" y="15">${p.name}</text>`;
    for(let k=0;k<=maxN;k+=Math.ceil(maxN/4)){
      g+=`<line class="gl" x1="${M.l}" x2="${W-M.r}" y1="${sy(k)}" y2="${sy(k)}"/>
          <text class="ax" x="${M.l-6}" y="${sy(k)+3.5}" text-anchor="end">${k}</text>`;
    }
    for(const b of p.hist){
      if(!b.n) continue;
      const x=sx(b.x0), w=Math.max(sx(b.x1)-sx(b.x0)-2,1), y=sy(b.n);  // 2px розрив поверхнею
      g+=`<rect class="hb" x="${x}" y="${y}" width="${w}" height="${H-M.b-y}"
            rx="3" fill="${p.color}" data-t="${esc(p.name)}: <b>${b.n}</b> послідовностей<br>log2 від ${fmt(b.x0)} до ${fmt(b.x1)}"/>`;
    }
    g+=`<line class="gl" x1="${sx(0)}" x2="${sx(0)}" y1="${M.t-6}" y2="${H-M.b}" stroke="#4a5d87"/>
        <text class="ax" x="${sx(0)}" y="${M.t-10}" text-anchor="middle">контроль</text>`;
    for(const v of [x0,0,x1]){
      g+=`<text class="ax" x="${sx(v)}" y="${H-M.b+15}" text-anchor="middle">${fmt(v,1)}</text>`;
    }
    g+=`<text class="ax" x="${(M.l+W-M.r)/2}" y="${H-3}" text-anchor="middle">log2 активності</text>`;
    out+=`<div class="card"><svg viewBox="0 0 ${W} ${H}">${g}</svg>
      <div class="legend" style="margin:8px 0 0">медіана ${fmt(p.median)} ·
      межі 5–95 % ${fmt(p.q05)}–${fmt(p.q95)}</div></div>`;
  }
  document.getElementById("dists").innerHTML=out;
}

/* ---------- різниці між типами клітин ---------- */
{
  const W=330,H=175,M={t:26,r:12,b:34,l:34};
  let out="";
  for(const p of D.pairs){
    const maxN=Math.max(...p.hist.map(b=>b.n));
    const x0=p.hist[0].x0, x1=p.hist[p.hist.length-1].x1;
    const sx=v=>M.l+(v-x0)/(x1-x0)*(W-M.l-M.r);
    const sy=n=>H-M.b-n/maxN*(H-M.t-M.b);
    let g=`<text class="ttl" x="${M.l}" y="15">${p.a} − ${p.b}</text>`;
    for(let k=0;k<=maxN;k+=Math.ceil(maxN/4)){
      g+=`<line class="gl" x1="${M.l}" x2="${W-M.r}" y1="${sy(k)}" y2="${sy(k)}"/>
          <text class="ax" x="${M.l-6}" y="${sy(k)+3.5}" text-anchor="end">${k}</text>`;
    }
    for(const b of p.hist){
      if(!b.n) continue;
      const mid=(b.x0+b.x1)/2;
      const x=sx(b.x0), w=Math.max(sx(b.x1)-sx(b.x0)-2,1), y=sy(b.n);
      g+=`<rect class="hb" x="${x}" y="${y}" width="${w}" height="${H-M.b-y}" rx="3"
            fill="${mid>=0?p.ca:p.cb}"
            data-t="<b>${b.n}</b> послідовностей<br>різниця log2 ${fmt(b.x0)}…${fmt(b.x1)}<br>${mid>=0?esc(p.a)+" сильніший":esc(p.b)+" сильніший"}"/>`;
    }
    g+=`<line x1="${sx(0)}" x2="${sx(0)}" y1="${M.t-6}" y2="${H-M.b}" stroke="#4a5d87"/>
        <text class="ax" x="${(M.l+W-M.r)/2}" y="${H-4}" text-anchor="middle">різниця log2 (нуль = однаково)</text>`;
    out+=`<div class="card"><svg viewBox="0 0 ${W} ${H}">${g}</svg>
      <div class="legend" style="margin:8px 0 0">розкид ${fmt(p.sd)} ·
      ${esc(p.a)} сильніший у ${(p.share_a*100).toFixed(0)} %</div></div>`;
  }
  document.getElementById("pairs").innerHTML=out;
}

/* ---------- рейтинг ---------- */
{
  const r=D.ranking, rowH=23, W=980, M={t:24,r:60,b:30,l:168};
  const H=M.t+M.b+r.length*rowH;
  const max=Math.max(...r.flatMap(d=>D.cells.map(c=>d[c])));
  const sx=v=>M.l+v/max*(W-M.l-M.r);
  let g="";
  for(let k=0;k<=max;k+=max>6?2:1){
    g+=`<line class="gl" x1="${sx(k)}" x2="${sx(k)}" y1="${M.t-8}" y2="${H-M.b+2}"/>
        <text class="ax" x="${sx(k)}" y="${M.t-13}" text-anchor="middle">${k}</text>`;
  }
  g+=`<line x1="${sx(1)}" x2="${sx(1)}" y1="${M.t-8}" y2="${H-M.b+2}" stroke="#4a5d87" stroke-dasharray="0"/>`;
  r.forEach((d,i)=>{
    const yb=M.t+i*rowH;
    const h=(rowH-6)/3;                       // три тонкі смужки, 2px розриву між ними
    g+=`<text class="ax" x="${M.l-9}" y="${yb+rowH/2+1}" text-anchor="end"
          font-family="ui-monospace,monospace">${esc(d.guid.slice(0,8))}</text>`;
    D.cells.forEach((c,j)=>{
      const y=yb+2+j*h, w=Math.max(sx(d[c])-M.l,1);
      g+=`<rect class="hb" x="${M.l}" y="${y}" width="${w}" height="${h-2}" rx="3"
            fill="${D.per_cell[c].color}"
            data-t="<b>${esc(d.guid)}</b><br>${D.cells.map(k=>
              `${esc(D.per_cell[k].name)}: <b>${fmt(d[k])}</b>`).join("<br>")}<br>довжина ${d.len} нт · GC ${d.gc}"/>`;
    });
    const bestc=D.cells.reduce((p,c)=>d[c]>d[p]?c:p,D.cells[0]);
    g+=`<text class="ax" x="${sx(d[bestc])+7}" y="${yb+rowH/2+1}" fill="#e8eefc">${fmt(d[bestc])}</text>`;
  });
  g+=`<text class="ax" x="${(M.l+W-M.r)/2}" y="${H-4}" text-anchor="middle">прогнозована активність (відношення до контролю; 1 = рівень контролю)</text>`;
  const s=document.getElementById("rank");
  s.setAttribute("viewBox",`0 0 ${W} ${H}`); s.innerHTML=g;
}

/* ---------- довжина проти прогнозу ---------- */
{
  const W=980,H=260,M={t:22,r:14,b:38,l:42};
  const xs=D.scatter.map(d=>d.x), x0=Math.min(...xs), x1=Math.max(...xs);
  const ys=D.scatter.flatMap(d=>D.cells.map(c=>d[c]));
  const y1=Math.max(...ys);
  const sx=v=>M.l+(v-x0)/(x1-x0)*(W-M.l-M.r);
  const sy=v=>H-M.b-v/y1*(H-M.t-M.b);
  let g="";
  for(let k=0;k<=y1;k+=y1>6?2:1){
    g+=`<line class="gl" x1="${M.l}" x2="${W-M.r}" y1="${sy(k)}" y2="${sy(k)}"/>
        <text class="ax" x="${M.l-7}" y="${sy(k)+3.5}" text-anchor="end">${k}</text>`;
  }
  g+=`<line x1="${M.l}" x2="${W-M.r}" y1="${sy(1)}" y2="${sy(1)}" stroke="#4a5d87"/>
      <text class="ax" x="${W-M.r}" y="${sy(1)-6}" text-anchor="end">рівень контролю</text>`;
  for(const d of D.scatter){
    for(const c of D.cells){
      g+=`<circle class="pt" cx="${sx(d.x)}" cy="${sy(d[c])}" r="2.6" fill="${D.per_cell[c].color}"
            fill-opacity="0.62"
            data-t="${esc(D.per_cell[c].name)}: <b>${fmt(d[c])}</b><br>довжина ${d.x} нт · GC ${d.gc}"/>`;
    }
  }
  for(const v of [x0, Math.round((x0+x1)/2), x1]){
    g+=`<text class="ax" x="${sx(v)}" y="${H-M.b+16}" text-anchor="middle">${v}</text>`;
  }
  g+=`<text class="ax" x="${(M.l+W-M.r)/2}" y="${H-5}" text-anchor="middle">довжина послідовності, нт</text>`;
  const s=document.getElementById("sc");
  s.setAttribute("viewBox",`0 0 ${W} ${H}`); s.innerHTML=g;
}

/* ---------- таблиця ---------- */
{
  const head=`<thead><tr><th>guid</th><th>довжина</th><th>GC</th>`
    + D.cells.map(c=>`<th><i class="dot" style="background:${D.per_cell[c].color};
        display:inline-block;margin-right:5px;vertical-align:middle"></i>${D.per_cell[c].name}</th>`).join("")
    + `</tr></thead>`;
  const row=r=>`<tr><td>${esc(r.guid)}</td><td>${r.len}</td><td>${r.gc.toFixed(3)}</td>`
    + D.cells.map(c=>`<td>${fmt(r[c],3)}</td>`).join("")+`</tr>`;
  const tbl=document.getElementById("tbl");
  const draw=f=>{
    const rows=(f?D.table.filter(r=>r.guid.toLowerCase().includes(f)):D.table);
    tbl.innerHTML=head+`<tbody>${rows.map(row).join("")}</tbody>`;
    document.getElementById("tn").textContent=
      rows.length===D.table.length?D.table.length:`${rows.length} з ${D.table.length}`;
  };
  draw("");
  document.getElementById("q").addEventListener("input",e=>draw(e.target.value.trim().toLowerCase()));
}

/* ---------- кореляції: прогноз проти виміряного ---------- */
{
  const t=D.train, hasT=t&&t.rho;
  const cell=c=>`<i class="dot" style="background:${D.per_cell[c].color};display:inline-block;
    margin-right:6px;vertical-align:middle"></i>${D.per_cell[c].name}`;
  let rows=D.cells.map(c=>{
    const p=D.rho[c], m=hasT?t.rho[c]:null;
    const flag=m&&Math.abs(p.len)-Math.abs(m.len)>0.15
      ? ` <b style="color:var(--mt)">сильніше за вимір</b>` : "";
    return `<tr><td>${cell(c)}</td>
      <td>${p.len>=0?"+":""}${fmt(p.len)}${flag}</td>
      <td>${hasT?(m.len>=0?"+":"")+fmt(m.len):"—"}</td>
      <td>${p.gc>=0?"+":""}${fmt(p.gc)}</td>
      <td>${hasT?(m.gc>=0?"+":"")+fmt(m.gc):"—"}</td></tr>`;
  }).join("");
  document.getElementById("rhotbl").innerHTML=
    `<table style="font-size:12px">
      <thead><tr><th>тип клітин</th><th>ρ довжина<br>прогноз</th><th>ρ довжина<br>вимір</th>
      <th>ρ GC<br>прогноз</th><th>ρ GC<br>вимір</th></tr></thead><tbody>${rows}</tbody></table>
      <p class="sub" style="margin:9px 0 0">ρ — ранговий коефіцієнт Спірмена: наскільки
      послідовно зростає прогноз разом із довжиною. Нуль означає відсутність зв'язку,
      одиниця — строгу відповідність.</p>`;
}

/* ---------- підказки на всіх марках ---------- */
document.querySelectorAll("[data-t]").forEach(el=>bind(el,el.getAttribute("data-t")));

/* ---------- обмеження ---------- */
{
  const t=D.train;
  let s=`<div class="warn"><b>Як це читати.</b> Це прогноз, а не вимір.`;
  if(t){
    s+=` Бенчмарк за складом збігається з навчальним набором
      (медіана довжини ${t.len_med.toFixed(0)} проти ${D.len_med.toFixed(0)} нт,
       GC ${t.gc_med.toFixed(3)} проти ${D.gc_med.toFixed(3)}),
      спільних guid ${t.overlap_guid}, однакових послідовностей ${t.overlap_seq}.`;
    if(t.median){
      s+=`<br><br><b>Діапазон навмисно вужчий за виміряний.</b> У вимірах медіани
        становлять ${D.cells.map(c=>`${esc(D.per_cell[c].name)} ${fmt(t.median[c])}`).join(", ")},
        у прогнозі — ${D.cells.map(c=>`${fmt(D.per_cell[c].median)}`).join(", ")}.
        Так працює калібрування: прогноз стиснуто до середнього, бо скоринг винагороджує
        правильний <i>порядок</i> і помірну похибку, а не відтворення крайніх значень.
        Числа тут не варто читати як «у стільки разів зросте активність».`;
    }
    if(t.best){
      const miss=D.cells.filter(c=>!D.best_pred["rel_"+c]);
      if(miss.length){
        s+=`<br><br><b>Жодна послідовність не має максимум у категорії
          «${miss.map(c=>esc(D.per_cell[c].name)).join(", ")}».</b>
          У виміряних даних така ситуація теж рідкісна
          (${miss.map(c=>`${esc(D.per_cell[c].name)} ${t.best["rel_"+c]||0} з ${t.n}`).join(", ")}),
          але не нульова — наслідок того ж стиснення.`;
      }
    }
  }
  s+=`<br><br>Навчальна вибірка IRES-LM могла перетинатися з бенчмарком — перевірити це
    ми не можемо, і це названо в розділі обмежень.</div>`;
  document.getElementById("limits").innerHTML=s;
}
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
