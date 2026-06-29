"""
Data analysis tool with interactive drill-down charts.
Click any bar/point to open a detail panel with mini charts.
"""

import os
import re
import ast
import uuid
import json
import webbrowser
import pandas as pd
import plotly.graph_objects as go
from langchain_core.tools import tool

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CACHE_PATH = os.path.join(DATA_DIR, "raw", "data_jobs.parquet")
FULL_CACHE_PATH = os.path.join(DATA_DIR, "raw", "data_jobs_full.parquet")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output")

_df: pd.DataFrame | None = None

# ── Theme ──────────────────────────────────────────────────────────────────────
DARK_BG  = "#080a12"
CARD_BG  = "#111827"
BORDER   = "rgba(255,255,255,0.06)"
TEXT     = "#e2e8f0"
MUTED    = "#64748b"
ACCENT   = "#6366f1"
CYAN     = "#22d3ee"
GREEN    = "#34d399"
PALETTE  = ["#6366f1","#7c3aed","#2563eb","#0891b2","#0d9488","#059669",
            "#d97706","#dc2626","#db2777","#9333ea","#0284c7","#0f766e",
            "#b45309","#b91c1c","#be185d","#7e22ce"]

PLOTLY_LAYOUT = dict(
    paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG,
    font=dict(family="Inter,system-ui,sans-serif", color=TEXT, size=13),
    margin=dict(l=16, r=16, t=56, b=16),
    hoverlabel=dict(bgcolor="#1e2535", bordercolor=BORDER, font=dict(color=TEXT, size=12)),
)
_AXIS_BASE = dict(gridcolor="#1e2535", zerolinecolor="#1e2535",
                  tickfont=dict(color=MUTED), title_font=dict(color=MUTED))


# ── Page template ──────────────────────────────────────────────────────────────
# Uses %%MARKERS%% to avoid f-string brace escaping hell with CSS/JS
PAGE_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>%%TITLE%%</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#080a12;--surface:#0f1219;--card:#161b27;
  --border:rgba(255,255,255,0.06);--border2:rgba(255,255,255,0.10);
  --text:#e2e8f0;--muted:#64748b;--muted2:#94a3b8;
  --accent:#6366f1;--cyan:#22d3ee;--green:#34d399;
  --panel:400px;--hdr:76px;--trans:.38s cubic-bezier(.4,0,.2,1);
}
html,body{height:100%;overflow:hidden;background:var(--bg);color:var(--text);
  font-family:'Inter',system-ui,sans-serif;font-size:14px;-webkit-font-smoothing:antialiased}

/* ── Header ── */
.hdr{
  height:var(--hdr);display:flex;align-items:center;justify-content:space-between;
  padding:0 28px;border-bottom:1px solid var(--border);
  background:linear-gradient(180deg,rgba(99,102,241,.06) 0%,transparent 100%);
  flex-shrink:0;
}
.hdr-left{display:flex;flex-direction:column;gap:4px}
.badge{
  display:inline-flex;align-items:center;gap:6px;
  font-size:10px;font-weight:600;letter-spacing:.08em;color:var(--muted);
  text-transform:uppercase;
}
.badge::before{content:'';width:6px;height:6px;border-radius:50%;
  background:var(--green);box-shadow:0 0 6px var(--green);animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
.page-title{
  font-size:18px;font-weight:700;
  background:linear-gradient(135deg,var(--accent),var(--cyan));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
}
.page-sub{font-size:12px;color:var(--muted)}
.hint{
  display:flex;align-items:center;gap:8px;
  font-size:12px;color:var(--muted);
  background:rgba(99,102,241,.08);border:1px solid rgba(99,102,241,.2);
  border-radius:8px;padding:8px 14px;transition:opacity .3s;
}
.hint svg{flex-shrink:0;color:var(--accent)}
.hint.hidden{opacity:0;pointer-events:none}

/* ── Body ── */
.body{display:flex;height:calc(100vh - var(--hdr));overflow:hidden}

/* ── Chart wrap ── */
.chart-wrap{
  flex:1;min-width:0;transition:flex var(--trans);
  display:flex;flex-direction:column;overflow:hidden;
}
#main-chart{flex:1;min-height:0}
#main-chart .plotly-graph-div{height:100%!important}

/* ── Panel ── */
.panel{
  width:0;overflow:hidden;flex-shrink:0;
  transition:width var(--trans);
  background:var(--surface);border-left:1px solid var(--border);
  position:relative;
}
.panel.open{width:var(--panel)}
.panel-inner{
  width:var(--panel);height:100%;
  overflow-y:auto;overflow-x:hidden;
  padding:22px 20px 40px;
}
.panel-inner::-webkit-scrollbar{width:4px}
.panel-inner::-webkit-scrollbar-track{background:transparent}
.panel-inner::-webkit-scrollbar-thumb{background:rgba(255,255,255,.1);border-radius:2px}

/* ── Panel header ── */
.panel-hdr{display:flex;align-items:flex-start;justify-content:space-between;margin-bottom:16px}
.panel-label{
  font-size:20px;font-weight:700;
  background:linear-gradient(135deg,var(--accent),var(--cyan));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  line-height:1.2;
}
.close-btn{
  background:rgba(255,255,255,.06);border:1px solid var(--border);
  color:var(--muted);border-radius:6px;padding:4px 8px;
  cursor:pointer;font-size:14px;transition:background .2s,color .2s;flex-shrink:0;
}
.close-btn:hover{background:rgba(255,255,255,.12);color:var(--text)}
.panel-meta{font-size:12px;color:var(--muted);margin-bottom:18px;line-height:1.5}

/* ── Stat cards ── */
.stat-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:22px}
.stat-card{
  background:var(--card);border:1px solid var(--border);
  border-radius:10px;padding:14px 12px;
}
.stat-val{font-size:20px;font-weight:700;line-height:1}
.stat-lbl{font-size:10px;color:var(--muted);margin-top:5px;
  text-transform:uppercase;letter-spacing:.06em;font-weight:500}

/* ── Section ── */
.section-ttl{
  font-size:11px;font-weight:600;color:var(--muted);
  text-transform:uppercase;letter-spacing:.07em;
  margin:20px 0 8px;display:flex;align-items:center;gap:6px;
}
.section-ttl::after{content:'';flex:1;height:1px;background:var(--border)}
.mini-chart{border-radius:8px;overflow:hidden;margin-bottom:4px}

/* ── Fade-in ── */
.fade-in{animation:fadeIn .35s ease forwards}
@keyframes fadeIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}

/* ── Tooltip overlay ── */
#cursor-tip{
  position:fixed;pointer-events:none;z-index:999;
  background:#1e2535;border:1px solid rgba(99,102,241,.3);
  border-radius:6px;padding:6px 10px;font-size:12px;color:var(--text);
  opacity:0;transition:opacity .15s;white-space:nowrap;
}
</style>
</head>
<body>
<div id="cursor-tip"></div>
<div class="hdr">
  <div class="hdr-left">
    <span class="badge">Live data &bull; 785K job postings</span>
    <h1 class="page-title">%%TITLE%%</h1>
    <p class="page-sub">%%SUBTITLE%%</p>
  </div>
  <div class="hint" id="hint">
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
      <circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/>
      <line x1="12" y1="16" x2="12.01" y2="16"/>
    </svg>
    %%HINT%%
  </div>
</div>
<div class="body">
  <div class="chart-wrap" id="chart-wrap">
    %%CHART_DIV%%
  </div>
  <div class="panel" id="panel">
    <div class="panel-inner" id="panel-inner">
      <div id="panel-body"></div>
    </div>
  </div>
</div>

<script>
const DRILL = %%DRILL_JSON%%;
const LABEL_EXPR = function(data){ var pt=data.points[0]; return %%LABEL_EXPR%%; };
let activeLabel = null;

const chartWrap = document.getElementById('chart-wrap');
const panel     = document.getElementById('panel');
const hint      = document.getElementById('hint');

// Attach click handler after Plotly renders
function attachClick(){
  const el = document.getElementById('main-chart');
  if(!el || !el.on) { setTimeout(attachClick, 150); return; }
  el.on('plotly_click', function(data){
    if(!data || !data.points || !data.points.length) return;
    const label = LABEL_EXPR(data);
    if(!label) return;
    if(label === activeLabel){ closePanel(); return; }
    activeLabel = label;
    openPanel(label);
  });
}
attachClick();

function openPanel(label){
  const d = DRILL[label] || DRILL[label.toUpperCase()] || DRILL[label.toLowerCase()];
  if(!d) return;
  hint.classList.add('hidden');
  panel.classList.add('open');
  renderPanel(label, d);
  setTimeout(() => { Plotly.Plots.resize('main-chart'); }, 420);
}

function closePanel(){
  activeLabel = null;
  panel.classList.remove('open');
  setTimeout(() => { Plotly.Plots.resize('main-chart'); }, 420);
}

function fmt(n){
  if(n==null||isNaN(n)) return 'N/A';
  if(n>=1e6) return (n/1e6).toFixed(1)+'M';
  if(n>=1e3) return (n/1e3).toFixed(0)+'k';
  return n.toString();
}

function renderPanel(label, d){
  const statsHtml = (d.stats||[]).map(s=>`
    <div class="stat-card">
      <div class="stat-val" style="color:${s.color||'#6366f1'}">${s.value}</div>
      <div class="stat-lbl">${s.label}</div>
    </div>`).join('');

  const barsHtml = (d.bars||[]).map((b,i)=>`
    <div class="section-ttl">${b.title}</div>
    <div class="mini-chart" id="mc-${i}"></div>`).join('');

  document.getElementById('panel-body').innerHTML = `
    <div class="panel-hdr">
      <div class="panel-label fade-in">${label}</div>
      <button class="close-btn" onclick="closePanel()">✕</button>
    </div>
    <p class="panel-meta fade-in">${d.meta||''}</p>
    <div class="stat-grid fade-in">${statsHtml}</div>
    ${barsHtml}
  `;

  (d.bars||[]).forEach((b,i)=>{
    const maxV = Math.max(...b.values);
    const colors = b.values.map(v=>{
      const t = v/maxV;
      const r1=[99,102,241], r2=[34,211,238];
      const r=Math.round(r1[0]+(r2[0]-r1[0])*t);
      const g=Math.round(r1[1]+(r2[1]-r1[1])*t);
      const bl=Math.round(r1[2]+(r2[2]-r1[2])*t);
      return `rgba(${r},${g},${bl},${0.55+0.45*t})`;
    });
    Plotly.newPlot(`mc-${i}`, [{
      type:'bar', orientation:'h',
      x: b.values, y: b.labels,
      marker: { color: colors, line:{width:0} },
      text: b.values.map(v=>fmt(v)),
      textposition:'outside',
      textfont:{color:'#64748b',size:10},
      hovertemplate:'<b>%{y}</b><br>%{x:,}<extra></extra>',
    }],{
      paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)',
      margin:{l:120,r:44,t:2,b:2},
      height: Math.max(80, b.labels.length*26 + 14),
      xaxis:{showgrid:false,showticklabels:false,zeroline:false},
      yaxis:{
        showgrid:false, tickfont:{size:11,color:'#94a3b8',family:'Inter'},
        categoryorder:'total ascending', automargin:true,
      },
      font:{family:'Inter',size:11},
    },{displayModeBar:false,responsive:true});
  });
}

document.addEventListener('keydown', e=>{ if(e.key==='Escape') closePanel(); });
</script>
</body>
</html>"""


def _make_page(
    fig: go.Figure,
    drill_data: dict,
    title: str,
    subtitle: str,
    hint: str,
    label_expr: str,
) -> str:
    chart_div = fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        div_id="main-chart",
        config={"displayModeBar": False, "responsive": True},
        default_width="100%",
        default_height="100%",
    )
    return (
        PAGE_TEMPLATE
        .replace("%%TITLE%%", title)
        .replace("%%SUBTITLE%%", subtitle)
        .replace("%%HINT%%", hint)
        .replace("%%CHART_DIV%%", chart_div)
        .replace("%%DRILL_JSON%%", json.dumps(drill_data, ensure_ascii=False))
        .replace("%%LABEL_EXPR%%", label_expr)
    )


def _save_page(html: str, slug: str) -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.abspath(os.path.join(OUTPUT_DIR, f"{slug}_{uuid.uuid4().hex[:6]}.html"))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    webbrowser.open(f"file://{path}")
    return path


def _load_df() -> pd.DataFrame:
    global _df
    if _df is None:
        path = FULL_CACHE_PATH if os.path.exists(FULL_CACHE_PATH) else CACHE_PATH
        if not os.path.exists(path):
            raise FileNotFoundError("Dataset not found. Run `python pipeline/ingest.py` first.")
        _df = pd.read_parquet(path)

        def parse_skills(val):
            if val is None or isinstance(val, float):
                return []
            if isinstance(val, list):
                return val
            try:
                parsed = ast.literal_eval(val)
                return parsed if isinstance(parsed, list) else []
            except (ValueError, SyntaxError):
                return []

        _df["_skills_list"] = _df["job_skills"].apply(parse_skills)
    return _df


# ── Analysis functions ─────────────────────────────────────────────────────────

def _skill_frequency(keyword: str) -> tuple[str, str]:
    df = _load_df()
    kw = keyword.lower()
    mask = (
        df["job_title_short"].str.lower().str.contains(kw, na=False) |
        df["job_title"].str.lower().str.contains(kw, na=False)
    )
    matched = df[mask]
    if matched.empty:
        return f"No job postings found for '{keyword}'.", ""

    from collections import Counter
    counter = Counter()
    for skills in matched["_skills_list"]:
        counter.update(s.strip().upper() for s in skills if s.strip())

    if not counter:
        return f"No skill data found in '{keyword}' postings ({len(matched):,} jobs).", ""

    top_n = 15
    skill_df = pd.DataFrame(counter.most_common(top_n), columns=["Skill", "Count"])
    skill_df["Pct"] = (skill_df["Count"] / len(matched) * 100).round(1)

    # ── Drill-down data ──
    exp = matched[["job_title_short", "salary_year_avg", "job_work_from_home",
                   "company_name", "_skills_list"]].copy()
    exp = exp.explode("_skills_list")
    exp["_skills_list"] = exp["_skills_list"].str.strip().str.upper()
    skill_set = set(skill_df["Skill"])
    exp = exp[exp["_skills_list"].isin(skill_set)]

    drill = {}
    for _, row in skill_df.iterrows():
        sk = row["Skill"]
        sk_rows = exp[exp["_skills_list"] == sk]
        sal = sk_rows["salary_year_avg"].dropna()
        sal = sal[sal.between(20_000, 500_000)]
        med_sal = int(sal.median()) if len(sal) > 0 else None
        remote_pct = float(sk_rows["job_work_from_home"].mean() * 100) if len(sk_rows) else 0
        top_titles = sk_rows["job_title_short"].dropna().value_counts().head(6)
        top_cos    = sk_rows["company_name"].dropna().value_counts().head(5)
        drill[sk] = {
            "meta": f"{row['Count']:,} job postings mention {sk} · {row['Pct']:.1f}% of {keyword.title()} jobs",
            "stats": [
                {"label": "Job Count",     "value": f"{row['Count']:,}", "color": "#6366f1"},
                {"label": "Median Salary", "value": f"${med_sal:,}/yr" if med_sal else "N/A", "color": "#22d3ee"},
                {"label": "Remote %",      "value": f"{remote_pct:.1f}%", "color": "#34d399"},
                {"label": "% of Role",     "value": f"{row['Pct']:.1f}%", "color": "#f59e0b"},
            ],
            "bars": [
                {"title": "Top Job Titles",
                 "labels": top_titles.index.tolist(), "values": top_titles.values.tolist()},
                {"title": "Top Companies",
                 "labels": top_cos.index.tolist(), "values": top_cos.values.tolist()},
            ],
        }

    # ── Main chart ──
    fig = go.Figure(go.Bar(
        x=skill_df["Count"], y=skill_df["Skill"], orientation="h",
        marker=dict(
            color=skill_df["Count"].tolist(),
            colorscale=[[0,"#312e81"],[0.35,ACCENT],[0.7,CYAN],[1.0,GREEN]],
            showscale=False, line=dict(width=0),
        ),
        customdata=skill_df[["Pct"]].values,
        hovertemplate="<b>%{y}</b><br>%{x:,} postings · %{customdata[0]:.1f}%<extra></extra>",
        text=skill_df["Count"].apply(lambda x: f"{x/1000:.0f}k"),
        textposition="outside", textfont=dict(color=MUTED, size=11),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=f"Top {top_n} Skills — <b>{keyword.title()}</b> Roles",
                   font=dict(size=15, color=TEXT), x=0.01, xanchor="left"),
        yaxis={**_AXIS_BASE, "categoryorder": "total ascending", "tickfont": dict(size=12, color=TEXT)},
        xaxis=dict(**_AXIS_BASE, title="Number of Job Postings"),
        bargap=0.3,
    )

    html = _make_page(
        fig, drill,
        title=f"Top Skills — {keyword.title()} Jobs",
        subtitle=f"Analysis of {len(matched):,} postings · 2023–2024 · Click any bar to explore",
        hint="Click any skill bar to see salary, remote %, and top companies",
        label_expr="pt.y",
    )
    path = _save_page(html, "skills")
    summary = (
        f"Analyzed {len(matched):,} '{keyword}' job postings.\n"
        f"Top skill: {skill_df.iloc[0]['Skill']} ({skill_df.iloc[0]['Count']:,} postings)\n"
        f"Top 10: {', '.join(skill_df['Skill'].head(10).tolist())}"
    )
    return summary, path


def _salary_by_title(keyword: str) -> tuple[str, str]:
    df = _load_df()
    df_sal = df.dropna(subset=["salary_year_avg"])
    df_sal = df_sal[df_sal["salary_year_avg"].between(20_000, 500_000)]
    kw = keyword.lower()
    matched = df_sal[
        df_sal["job_title_short"].str.lower().str.contains(kw, na=False) |
        df_sal["job_title"].str.lower().str.contains(kw, na=False)
    ].copy()
    if matched.empty:
        return f"No salary data found for '{keyword}' roles.", ""

    order = (matched.groupby("job_title_short")["salary_year_avg"]
             .median().sort_values().tail(8).index.tolist())
    plot_df = matched[matched["job_title_short"].isin(order)]

    def hex_to_rgba(h: str, a: float) -> str:
        h = h.lstrip("#")
        r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
        return f"rgba({r},{g},{b},{a})"

    drill = {}
    fig = go.Figure()
    for i, title in enumerate(order):
        c = PALETTE[i % len(PALETTE)]
        subset = plot_df[plot_df["job_title_short"] == title]
        fig.add_trace(go.Box(
            y=subset["salary_year_avg"], name=title,
            marker_color=c, line_color=c,
            fillcolor=hex_to_rgba(c, 0.12), boxmean="sd",
            hovertemplate=f"<b>{title}</b><br>$%{{y:,.0f}}<extra></extra>",
        ))
        top_cos = subset["company_name"].dropna().value_counts().head(6)
        top_loc = subset["job_country"].dropna().value_counts().head(5)
        sal = subset["salary_year_avg"]
        drill[title] = {
            "meta": f"{len(subset):,} postings with salary data",
            "stats": [
                {"label": "Median",  "value": f"${sal.median():,.0f}", "color": ACCENT},
                {"label": "Mean",    "value": f"${sal.mean():,.0f}", "color": CYAN},
                {"label": "75th %",  "value": f"${sal.quantile(.75):,.0f}", "color": GREEN},
                {"label": "Count",   "value": f"{len(subset):,}", "color": "#f59e0b"},
            ],
            "bars": [
                {"title": "Top Hiring Companies",
                 "labels": top_cos.index.tolist(), "values": top_cos.values.tolist()},
                {"title": "Top Countries",
                 "labels": top_loc.index.tolist(), "values": top_loc.values.tolist()},
            ],
        }

    overall_med = matched["salary_year_avg"].median()
    fig.add_hline(y=overall_med, line_dash="dash", line_color=CYAN, line_width=1.5,
                  annotation_text=f"  Median ${overall_med:,.0f}",
                  annotation_font=dict(color=CYAN, size=11))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=f"Salary Distribution — <b>{keyword.title()}</b>",
                   font=dict(size=15, color=TEXT), x=0.01, xanchor="left"),
        yaxis=dict(**_AXIS_BASE, title="Annual Salary (USD)",
                   tickprefix="$", tickformat=","),
        xaxis=dict(**_AXIS_BASE, title=""),
        showlegend=False, boxmode="group",
    )

    html = _make_page(
        fig, drill,
        title=f"Salary Distribution — {keyword.title()}",
        subtitle=f"{len(matched):,} postings with salary data · Click a box to see top companies",
        hint="Click any box to see top companies and locations paying that salary",
        label_expr="pt.x",
    )
    path = _save_page(html, "salary")
    summary = (
        f"Salary data for {len(matched):,} '{keyword}' postings.\n"
        f"Median: ${matched['salary_year_avg'].median():,.0f}/yr | "
        f"Mean: ${matched['salary_year_avg'].mean():,.0f}/yr\n"
        f"Range: ${matched['salary_year_avg'].min():,.0f} – ${matched['salary_year_avg'].max():,.0f}"
    )
    return summary, path


def _location_breakdown(keyword: str) -> tuple[str, str]:
    df = _load_df()
    df_valid = df.dropna(subset=["job_country"])
    kw = keyword.lower()
    matched = df_valid[
        df_valid["job_title_short"].str.lower().str.contains(kw, na=False) |
        df_valid["job_title"].str.lower().str.contains(kw, na=False)
    ]
    if matched.empty:
        return f"No location data found for '{keyword}'.", ""

    country_counts = matched["job_country"].value_counts().head(20).reset_index()
    country_counts.columns = ["Country", "Count"]
    country_counts["Pct"] = (country_counts["Count"] / country_counts["Count"].sum() * 100).round(1)

    drill = {}
    for _, row in country_counts.iterrows():
        c_rows = matched[matched["job_country"] == row["Country"]]
        top_titles = c_rows["job_title_short"].dropna().value_counts().head(6)
        top_cities = c_rows["job_location"].dropna().value_counts().head(6)
        remote_pct = float(c_rows["job_work_from_home"].mean() * 100)
        sal = c_rows["salary_year_avg"].dropna()
        sal = sal[sal.between(20_000, 500_000)]
        med_sal = int(sal.median()) if len(sal) > 0 else None
        drill[row["Country"]] = {
            "meta": f"{row['Count']:,} postings · {row['Pct']:.1f}% of all {keyword.title()} jobs",
            "stats": [
                {"label": "Job Count",     "value": f"{row['Count']:,}", "color": ACCENT},
                {"label": "Share",         "value": f"{row['Pct']:.1f}%", "color": CYAN},
                {"label": "Remote %",      "value": f"{remote_pct:.1f}%", "color": GREEN},
                {"label": "Median Salary", "value": f"${med_sal:,}/yr" if med_sal else "N/A", "color": "#f59e0b"},
            ],
            "bars": [
                {"title": "Top Job Titles",
                 "labels": top_titles.index.tolist(), "values": top_titles.values.tolist()},
                {"title": "Top Cities",
                 "labels": top_cities.index.tolist(), "values": top_cities.values.tolist()},
            ],
        }

    fig = go.Figure(go.Bar(
        x=country_counts["Count"], y=country_counts["Country"], orientation="h",
        marker=dict(
            color=country_counts["Count"].tolist(),
            colorscale=[[0,"#1e3a5f"],[0.5,"#2563eb"],[1.0,CYAN]],
            showscale=False, line=dict(width=0),
        ),
        customdata=country_counts[["Pct"]].values,
        hovertemplate="<b>%{y}</b><br>%{x:,} jobs · %{customdata[0]:.1f}%<extra></extra>",
        text=country_counts["Pct"].apply(lambda x: f"{x:.1f}%"),
        textposition="outside", textfont=dict(color=MUTED, size=11),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=f"Geographic Distribution — <b>{keyword.title()}</b> Jobs",
                   font=dict(size=15, color=TEXT), x=0.01, xanchor="left"),
        yaxis={**_AXIS_BASE, "categoryorder": "total ascending", "tickfont": dict(size=12, color=TEXT)},
        xaxis=dict(**_AXIS_BASE, title="Number of Postings"),
        bargap=0.3,
    )

    html = _make_page(
        fig, drill,
        title=f"Location Breakdown — {keyword.title()} Jobs",
        subtitle=f"{len(matched):,} postings across {matched['job_country'].nunique()} countries · Click a country to explore",
        hint="Click any country bar to see top cities, titles, and salary data",
        label_expr="pt.y",
    )
    path = _save_page(html, "location")
    summary = (
        f"Location breakdown for {len(matched):,} '{keyword}' postings.\n"
        f"Top country: {country_counts.iloc[0]['Country']} ({country_counts.iloc[0]['Count']:,} jobs)\n"
        f"Top 5: {', '.join(country_counts['Country'].head(5).tolist())}"
    )
    return summary, path


def _jobs_over_time(keyword: str) -> tuple[str, str]:
    df = _load_df()
    df_valid = df.dropna(subset=["job_posted_date"])
    kw = keyword.lower()
    matched = df_valid[
        df_valid["job_title_short"].str.lower().str.contains(kw, na=False) |
        df_valid["job_title"].str.lower().str.contains(kw, na=False)
    ].copy()
    if matched.empty:
        return f"No postings found for '{keyword}'.", ""

    matched["posted_month"] = (
        pd.to_datetime(matched["job_posted_date"], errors="coerce")
        .dt.to_period("M").astype(str)
    )
    matched = matched.dropna(subset=["posted_month"])
    trend = matched.groupby("posted_month").size().reset_index(name="Count")
    trend = trend.sort_values("posted_month")
    trend["MA3"] = trend["Count"].rolling(3, center=True).mean()

    # Drill data per month
    drill = {}
    for _, row in trend.iterrows():
        month_rows = matched[matched["posted_month"] == row["posted_month"]]
        from collections import Counter
        c = Counter()
        for skills in month_rows["_skills_list"]:
            c.update(s.strip().upper() for s in skills if s.strip())
        top_skills = pd.Series(dict(c.most_common(6)))
        top_cos = month_rows["company_name"].dropna().value_counts().head(5)
        prev = trend[trend["posted_month"] < row["posted_month"]]["Count"]
        mom = float((row["Count"] - prev.iloc[-1]) / prev.iloc[-1] * 100) if len(prev) else 0
        drill[row["posted_month"]] = {
            "meta": f"{row['Count']:,} postings in {row['posted_month']}",
            "stats": [
                {"label": "Postings",   "value": f"{row['Count']:,}", "color": ACCENT},
                {"label": "MoM Change", "value": f"{mom:+.1f}%", "color": GREEN if mom >= 0 else "#f87171"},
                {"label": "3-mo Avg",   "value": f"{row['MA3']:.0f}" if pd.notna(row["MA3"]) else "N/A", "color": CYAN},
                {"label": "Cum. Total", "value": f"{matched[matched['posted_month']<=row['posted_month']].shape[0]:,}", "color": "#f59e0b"},
            ],
            "bars": [
                {"title": "Top Skills This Month",
                 "labels": top_skills.index.tolist(), "values": [int(v) for v in top_skills.values.tolist()]},
                {"title": "Top Hiring Companies",
                 "labels": top_cos.index.tolist(), "values": top_cos.values.tolist()},
            ],
        }

    peak = trend.loc[trend["Count"].idxmax()]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=trend["posted_month"], y=trend["Count"],
        fill="tozeroy", fillcolor="rgba(99,102,241,0.1)",
        line=dict(color=ACCENT, width=2.5),
        mode="lines+markers",
        marker=dict(size=6, color=ACCENT, line=dict(color=DARK_BG, width=2)),
        name="Monthly postings",
        hovertemplate="<b>%{x}</b><br>%{y:,} postings<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=trend["posted_month"], y=trend["MA3"],
        line=dict(color=CYAN, width=2, dash="dot"),
        mode="lines", name="3-month avg",
        hovertemplate="<b>%{x}</b><br>3-mo avg: %{y:.0f}<extra></extra>",
    ))
    fig.add_annotation(
        x=peak["posted_month"], y=peak["Count"],
        text=f"Peak: {peak['Count']:,}",
        showarrow=True, arrowhead=2, arrowcolor=CYAN,
        font=dict(color=CYAN, size=11),
        bgcolor=CARD_BG, bordercolor=BORDER, borderpad=4,
    )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=f"Posting Trend — <b>{keyword.title()}</b> Jobs Over Time",
                   font=dict(size=15, color=TEXT), x=0.01, xanchor="left"),
        xaxis=dict(**_AXIS_BASE, title="Month", tickangle=-30),
        yaxis=dict(**_AXIS_BASE, title="Postings"),
        legend=dict(bgcolor=CARD_BG, bordercolor=BORDER, borderwidth=1,
                    font=dict(color=MUTED, size=11)),
    )

    html = _make_page(
        fig, drill,
        title=f"Hiring Trend — {keyword.title()}",
        subtitle=f"{len(matched):,} postings across {len(trend)} months · Click any point to explore",
        hint="Click any data point to see top skills and companies for that month",
        label_expr="pt.x",
    )
    path = _save_page(html, "trend")
    summary = (
        f"Posting trend for '{keyword}' across {len(trend)} months.\n"
        f"Total: {len(matched):,} postings · Peak: {peak['posted_month']} ({peak['Count']:,})"
    )
    return summary, path


def _remote_vs_onsite(keyword: str) -> tuple[str, str]:
    df = _load_df()
    kw = keyword.lower()
    matched = df[
        df["job_title_short"].str.lower().str.contains(kw, na=False) |
        df["job_title"].str.lower().str.contains(kw, na=False)
    ].copy()
    if matched.empty:
        return f"No postings found for '{keyword}'.", ""

    matched["Work Type"] = matched["job_work_from_home"].map(
        {True: "Remote", False: "On-site"}
    ).fillna("Unknown")
    counts = matched["Work Type"].value_counts().reset_index()
    counts.columns = ["Work Type", "Count"]

    drill = {}
    color_map = {"Remote": CYAN, "On-site": ACCENT, "Unknown": MUTED}
    for _, row in counts.iterrows():
        wt_rows = matched[matched["Work Type"] == row["Work Type"]]
        top_titles = wt_rows["job_title_short"].dropna().value_counts().head(6)
        top_countries = wt_rows["job_country"].dropna().value_counts().head(5)
        sal = wt_rows["salary_year_avg"].dropna()
        sal = sal[sal.between(20_000, 500_000)]
        med_sal = int(sal.median()) if len(sal) > 0 else None
        drill[row["Work Type"]] = {
            "meta": f"{row['Count']:,} {row['Work Type'].lower()} postings",
            "stats": [
                {"label": "Job Count",     "value": f"{row['Count']:,}", "color": color_map.get(row["Work Type"], ACCENT)},
                {"label": "% of Total",    "value": f"{row['Count']/len(matched)*100:.1f}%", "color": CYAN},
                {"label": "Median Salary", "value": f"${med_sal:,}" if med_sal else "N/A", "color": GREEN},
                {"label": "# Countries",   "value": str(wt_rows["job_country"].nunique()), "color": "#f59e0b"},
            ],
            "bars": [
                {"title": "Top Job Titles",
                 "labels": top_titles.index.tolist(), "values": top_titles.values.tolist()},
                {"title": "Top Countries",
                 "labels": top_countries.index.tolist(), "values": top_countries.values.tolist()},
            ],
        }

    remote_pct = matched["job_work_from_home"].mean() * 100
    colors = [color_map.get(w, MUTED) for w in counts["Work Type"]]
    fig = go.Figure(go.Pie(
        labels=counts["Work Type"], values=counts["Count"], hole=0.58,
        marker=dict(colors=colors, line=dict(color=DARK_BG, width=3)),
        textinfo="label+percent", textfont=dict(size=13, color=TEXT),
        hovertemplate="<b>%{label}</b><br>%{value:,} jobs<br>%{percent}<extra></extra>",
        pull=[0.04]*len(counts),
    ))
    fig.add_annotation(
        text=f"<b>{remote_pct:.1f}%</b><br><span style='font-size:11px;fill:#64748b'>Remote</span>",
        x=0.5, y=0.5, showarrow=False, font=dict(size=24, color=CYAN),
        xanchor="center", yanchor="middle",
    )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=f"Remote vs On-site — <b>{keyword.title()}</b>",
                   font=dict(size=15, color=TEXT), x=0.01, xanchor="left"),
        legend=dict(bgcolor=CARD_BG, bordercolor=BORDER, borderwidth=1,
                    font=dict(color=MUTED, size=12),
                    orientation="h", x=0.5, xanchor="center", y=-0.05),
    )

    html = _make_page(
        fig, drill,
        title=f"Remote vs On-site — {keyword.title()}",
        subtitle=f"{len(matched):,} total postings · Click a segment to explore",
        hint="Click any donut segment to see top titles and countries",
        label_expr="pt.label",
    )
    path = _save_page(html, "remote")
    summary = (
        f"Work arrangement for {len(matched):,} '{keyword}' postings.\n"
        f"Remote: {remote_pct:.1f}% | On-site: {100 - remote_pct:.1f}%"
    )
    return summary, path


# ── Router ─────────────────────────────────────────────────────────────────────

def _extract_keyword(request: str) -> str:
    req = request.lower()
    patterns = [
        r"(?:for|about|in|mentioning|related to|demand for|trend(?:s)? (?:in|for)|skills (?:in|for)|salary (?:for|of)|location (?:for|of))\s+['\"]?([a-zA-Z0-9\s\+\#\.]+?)['\"]?(?:\s+jobs?|\s+roles?|\s+postings?|\s+skills?|$)",
        r"['\"]([^'\"]+)['\"]",
    ]
    for pat in patterns:
        m = re.search(pat, req)
        if m:
            return m.group(1).strip()
    words = [w for w in re.split(r'\s+', req) if len(w) > 3]
    return words[-1] if words else "data science"


def _route(request: str) -> tuple[str, str]:
    req = request.lower()
    keyword = _extract_keyword(request)
    if any(w in req for w in ("salary", "pay", "compensation", "wage", "earn")):
        return _salary_by_title(keyword)
    if any(w in req for w in ("location", "city", "country", "where", "geo")):
        return _location_breakdown(keyword)
    if any(w in req for w in ("trend", "over time", "month", "growth", "change")):
        return _jobs_over_time(keyword)
    if any(w in req for w in ("remote", "work from home", "on-site", "hybrid")):
        return _remote_vs_onsite(keyword)
    return _skill_frequency(keyword)


@tool
def analyze_data(analysis_request: str) -> str:
    """Run statistical analysis on the job postings dataset and generate an interactive chart.
    Supports: skill demand, salary distributions, location/country breakdown, posting trends over time, remote vs on-site split.
    The chart will automatically open in your browser.
    Example requests:
    - 'top skills in data engineer jobs'
    - 'salary for machine learning engineer'
    - 'location breakdown for data scientist'
    - 'trend over time for AI engineer'
    - 'remote vs onsite for data analyst'"""
    try:
        summary, path = _route(analysis_request)
        if path:
            return f"{summary}\n\nChart opened in browser: {path}"
        return summary
    except FileNotFoundError as e:
        return f"ERROR: {e}"
    except Exception as e:
        return f"Analysis failed: {e}"
