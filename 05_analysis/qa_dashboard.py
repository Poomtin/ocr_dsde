"""
QA Dashboard - generate a single self-contained HTML report with rich, interactive
visualizations for the cleaned election dataset.

Output: outputs/qa_dashboard/index.html

Run:
    python 05_analysis/qa_dashboard.py
"""
from __future__ import annotations

import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.append(str(Path(__file__).parent.parent))
from config import (
    CLEANED_DIR,
    OUTPUT_DIR,
    CONSTITUENCY_NAME,
    CONSTITUENCY_CANDIDATE_PARTIES,
    PARTY_NAMES,
)

OUT_DIR = OUTPUT_DIR / "qa_dashboard"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ===== Tambon name mapping (mangled OCR prefix -> clean Thai name) =====
TAMBON_PREFIX_MAP = {
    "ตำบลคณฑ_": "ตำบลคณฑี",
    "ตำบลคลองแม_ลาย": "ตำบลคลองแม่ลาย",
    "ตำบลท_าข_นราม": "ตำบลท่าขุนราม",
    "ตำบลธำมรงค_": "ตำบลธำมรงค์",
    "ตำบลนครช_ม": "ตำบลนครชุม",
    "นอกเขต": "นอกเขต",
}

# Brand-style colors per major party (consistent across all charts)
PARTY_COLORS = {
    "พรรคประชาชน": "#FF6B35",
    "ประชาชน": "#FF6B35",
    "พรรคกล้าธรรม": "#1E88E5",
    "กล้าธรรม": "#1E88E5",
    "พรรคภูมิใจไทย": "#0D47A1",
    "ภูมิใจไทย": "#0D47A1",
    "พรรคเพื่อไทย": "#D32F2F",
    "เพื่อไทย": "#D32F2F",
    "พรรคประชาธิปัตย์": "#00BCD4",
    "ประชาธิปัตย์": "#00BCD4",
    "พรรคเศรษฐกิจ": "#FBC02D",
    "เศรษฐกิจ": "#FBC02D",
    "เพื่อชาติไทย": "#7B1FA2",
    "รวมไทยสร้างชาติ": "#388E3C",
}
DEFAULT_PALETTE = px.colors.qualitative.Set3


def map_tambon(value: str) -> str:
    text = str(value or "")
    for prefix, name in TAMBON_PREFIX_MAP.items():
        if text.startswith(prefix):
            return name
    return text or "unknown"


def _to_bool(v, default=False):
    if pd.isna(v):
        return default
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in {"true", "1", "yes", "y"}


def load_data() -> pd.DataFrame:
    path = CLEANED_DIR / "election_results_cleaned.csv"
    df = pd.read_csv(path)
    df["ตำบล"] = df["polling_unit_id"].apply(map_tambon)
    df["needs_review_b"] = df.get("needs_review", False).apply(_to_bool)
    df["ballot_sum_match_b"] = df.get("ballot_sum_match", True).apply(lambda x: _to_bool(x, True))
    return df


# =============================================================================
# Chart builders — each returns a plotly Figure
# =============================================================================

def chart_constituency_overview(df: pd.DataFrame) -> go.Figure:
    """Horizontal bar of candidate totals with party labels & brand colors."""
    cdf = df[df["ballot_kind"] == "constituency"].copy()
    rows = []
    for n, party in CONSTITUENCY_CANDIDATE_PARTIES.items():
        col = f"candidate_{n}_votes"
        if col not in cdf.columns:
            continue
        total = int(pd.to_numeric(cdf[col], errors="coerce").fillna(0).sum())
        rows.append({
            "candidate": f"#{n}",
            "party": party or "(ว่าง)",
            "votes": total,
        })
    rdf = pd.DataFrame(rows).sort_values("votes", ascending=True)
    rdf["color"] = rdf["party"].map(lambda p: PARTY_COLORS.get(p, "#888"))
    rdf["label"] = rdf.apply(lambda r: f"{r['candidate']} {r['party']}", axis=1)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=rdf["votes"],
        y=rdf["label"],
        orientation="h",
        marker_color=rdf["color"],
        text=[f"{v:,}" for v in rdf["votes"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>คะแนน: %{x:,}<extra></extra>",
    ))
    total = int(rdf["votes"].sum())
    fig.update_layout(
        title=f"คะแนนผู้สมัคร ส.ส. แบบแบ่งเขต (รวม {total:,} คะแนน)",
        xaxis_title="คะแนน",
        yaxis_title="",
        margin=dict(l=160, r=80, t=70, b=40),
        height=380,
        plot_bgcolor="white",
    )
    fig.update_xaxes(gridcolor="#eee")
    return fig


def chart_party_list_top(df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    pdf = df[df["ballot_kind"] == "party_list"].copy()
    party_cols = sorted([c for c in pdf.columns if c.startswith("party_") and c.endswith("_votes")])
    totals = pdf[party_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum().sort_values(ascending=False)
    totals = totals.head(top_n)

    rows = []
    for col, val in totals.items():
        name = col.replace("party_", "").replace("_votes", "")
        rows.append({"party": name, "votes": int(val)})
    rdf = pd.DataFrame(rows).iloc[::-1]  # reverse for horizontal bar
    rdf["color"] = rdf["party"].map(lambda p: PARTY_COLORS.get(p, "#A0AEC0"))

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=rdf["votes"],
        y=rdf["party"],
        orientation="h",
        marker_color=rdf["color"],
        text=[f"{v:,}" for v in rdf["votes"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>คะแนน: %{x:,}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Top {top_n} พรรค — บัตรเลือกตั้งบัญชีรายชื่อ (party-list)",
        xaxis_title="คะแนน",
        height=460,
        margin=dict(l=170, r=80, t=70, b=40),
        plot_bgcolor="white",
    )
    fig.update_xaxes(gridcolor="#eee")
    return fig


def chart_winner_per_tambon(df: pd.DataFrame) -> go.Figure:
    """Stacked: dominant candidate per tambon (constituency)."""
    cdf = df[df["ballot_kind"] == "constituency"].copy()
    cand_cols = [f"candidate_{i}_votes" for i in range(1, 8)]
    agg = cdf.groupby("ตำบล")[cand_cols].apply(lambda g: g.apply(pd.to_numeric, errors="coerce").fillna(0).sum())
    agg = agg.reset_index().melt(id_vars="ตำบล", var_name="candidate", value_name="votes")
    agg["candidate_num"] = agg["candidate"].str.extract(r"(\d+)").astype(int)
    agg["พรรค"] = agg["candidate_num"].map(CONSTITUENCY_CANDIDATE_PARTIES).fillna("(ว่าง)")
    agg["label"] = agg.apply(lambda r: f"#{r['candidate_num']} {r['พรรค']}", axis=1)

    # order tambons by total
    order = agg.groupby("ตำบล")["votes"].sum().sort_values(ascending=False).index.tolist()
    agg["ตำบล"] = pd.Categorical(agg["ตำบล"], categories=order, ordered=True)

    fig = px.bar(
        agg.sort_values(["ตำบล", "candidate_num"]),
        x="ตำบล", y="votes", color="label",
        color_discrete_map={f"#{n} {p or '(ว่าง)'}": PARTY_COLORS.get(p, DEFAULT_PALETTE[i % len(DEFAULT_PALETTE)])
                            for i, (n, p) in enumerate(CONSTITUENCY_CANDIDATE_PARTIES.items())},
        labels={"votes": "คะแนน", "label": "ผู้สมัคร"},
        title="คะแนนผู้สมัครรายตำบล (constituency)",
    )
    fig.update_layout(barmode="stack", height=480, plot_bgcolor="white",
                      margin=dict(l=60, r=20, t=70, b=40),
                      legend=dict(orientation="h", yanchor="bottom", y=-0.35))
    fig.update_yaxes(gridcolor="#eee")
    return fig


def chart_split_ticket(df: pd.DataFrame) -> go.Figure:
    """For each polling unit: did the winning constituency candidate's party
    match the winning party-list party?"""
    cdf = df[df["ballot_kind"] == "constituency"].copy()
    plr = df[df["ballot_kind"] == "party_list"].copy()

    cand_cols = [f"candidate_{i}_votes" for i in range(1, 8)]
    cdf[cand_cols] = cdf[cand_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    cdf["winner_cand"] = cdf[cand_cols].idxmax(axis=1).str.extract(r"(\d+)").astype(int)
    cdf["winner_party_c"] = cdf["winner_cand"].map(CONSTITUENCY_CANDIDATE_PARTIES)
    # normalize prefix for compare
    cdf["winner_party_norm"] = cdf["winner_party_c"].str.replace("พรรค", "", regex=False)

    party_cols = [c for c in plr.columns if c.startswith("party_") and c.endswith("_votes")]
    plr[party_cols] = plr[party_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    plr["winner_party_pl"] = plr[party_cols].idxmax(axis=1).str.replace("party_", "").str.replace("_votes", "")

    merged = cdf[["polling_unit_id", "ตำบล", "winner_party_norm"]].merge(
        plr[["polling_unit_id", "winner_party_pl"]], on="polling_unit_id", how="inner"
    )
    merged["match"] = merged["winner_party_norm"] == merged["winner_party_pl"]

    counts = merged["match"].value_counts()
    same = int(counts.get(True, 0))
    diff = int(counts.get(False, 0))

    # Sankey-like flow
    pairs = merged.groupby(["winner_party_norm", "winner_party_pl"]).size().reset_index(name="count")
    all_parties = pd.unique(pairs[["winner_party_norm", "winner_party_pl"]].values.ravel())
    src_nodes = [f"เขต: {p}" for p in all_parties]
    tgt_nodes = [f"บช: {p}" for p in all_parties]
    nodes = src_nodes + tgt_nodes
    src_idx = {n: i for i, n in enumerate(src_nodes)}
    tgt_idx = {n: i + len(src_nodes) for i, n in enumerate(tgt_nodes)}

    sources = [src_idx[f"เขต: {r.winner_party_norm}"] for r in pairs.itertuples()]
    targets = [tgt_idx[f"บช: {r.winner_party_pl}"] for r in pairs.itertuples()]
    values = pairs["count"].tolist()

    def hex_to_rgba(hex_color: str, alpha: float) -> str:
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"

    node_colors = [PARTY_COLORS.get(p, "#A0AEC0") for p in all_parties] * 2
    link_colors = []
    for r in pairs.itertuples():
        same_flag = r.winner_party_norm == r.winner_party_pl
        base = PARTY_COLORS.get(r.winner_party_norm, "#A0AEC0")
        link_colors.append(hex_to_rgba(base, 0.75 if same_flag else 0.25))

    fig = go.Figure(go.Sankey(
        node=dict(label=nodes, color=node_colors, pad=18, thickness=18),
        link=dict(source=sources, target=targets, value=values, color=link_colors,
                  hovertemplate="%{source.label} → %{target.label}<br>%{value} หน่วย<extra></extra>"),
    ))
    fig.update_layout(
        title=f"Split-ticket flow — ผู้ชนะเขต → ผู้ชนะบัญชีรายชื่อ "
              f"(เหมือน {same}, ต่าง {diff} หน่วย)",
        height=520, margin=dict(l=10, r=10, t=70, b=20),
    )
    return fig


def chart_turnout(df: pd.DataFrame) -> go.Figure:
    cdf = df[df["ballot_kind"] == "constituency"].copy()
    cdf["good"] = pd.to_numeric(cdf["good_ballots"], errors="coerce").fillna(0)
    cdf["bad"] = pd.to_numeric(cdf["bad_ballots"], errors="coerce").fillna(0)
    cdf["nv"] = pd.to_numeric(cdf.get("no_vote_ballots", 0), errors="coerce").fillna(0)
    cdf["tot"] = pd.to_numeric(cdf["total_ballots"], errors="coerce").fillna(0)
    cdf["valid_ratio"] = (cdf["good"] / cdf["tot"]).replace([np.inf, -np.inf], np.nan)
    cdf = cdf.dropna(subset=["valid_ratio"])

    fig = px.box(
        cdf, x="ตำบล", y="valid_ratio", points="all",
        color="ตำบล", hover_data=["station_id", "good", "bad", "nv", "tot"],
        labels={"valid_ratio": "สัดส่วนบัตรดี / บัตรทั้งหมด"},
        title="คุณภาพการเลือกตั้ง — สัดส่วนบัตรดีรายหน่วย แยกตำบล",
    )
    fig.update_layout(height=420, plot_bgcolor="white", showlegend=False,
                      margin=dict(l=60, r=20, t=70, b=40))
    fig.update_yaxes(gridcolor="#eee", range=[0.7, 1.02], tickformat=".0%")
    return fig


def chart_unit_heatmap(df: pd.DataFrame) -> go.Figure:
    """Heatmap: candidate share per polling unit (constituency)."""
    cdf = df[df["ballot_kind"] == "constituency"].copy()
    cand_cols = [f"candidate_{i}_votes" for i in range(1, 8)]
    cdf[cand_cols] = cdf[cand_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    cdf["sum"] = cdf[cand_cols].sum(axis=1)
    cdf = cdf[cdf["sum"] > 0]
    for c in cand_cols:
        cdf[c + "_pct"] = cdf[c] / cdf["sum"]

    cdf["unit_label"] = cdf["ตำบล"] + " #" + cdf["station_id"].astype(str)
    cdf = cdf.sort_values(["ตำบล", "station_id"])

    z = cdf[[c + "_pct" for c in cand_cols]].values
    x_labels = [f"#{n} {p or '(ว่าง)'}" for n, p in CONSTITUENCY_CANDIDATE_PARTIES.items()]
    y_labels = cdf["unit_label"].tolist()

    fig = go.Figure(go.Heatmap(
        z=z, x=x_labels, y=y_labels,
        colorscale="YlOrRd",
        zmin=0, zmax=1,
        colorbar=dict(title="ส่วนแบ่ง", tickformat=".0%"),
        hovertemplate="<b>%{y}</b><br>%{x}: %{z:.1%}<extra></extra>",
    ))
    fig.update_layout(
        title="ส่วนแบ่งคะแนนผู้สมัคร (เปอร์เซ็นต์) ทุกหน่วยเลือกตั้ง",
        height=max(480, 14 * len(y_labels)),
        margin=dict(l=180, r=20, t=70, b=80),
    )
    return fig


def chart_quality_scorecard(df: pd.DataFrame) -> go.Figure:
    n = len(df)
    review = int(df["needs_review_b"].sum())
    bsm = int((~df["ballot_sum_match_b"]).sum())
    conf = pd.to_numeric(df.get("ocr_confidence", 0), errors="coerce")
    avg_conf = float(conf.mean()) if len(conf) else 0
    min_conf = float(conf.min()) if len(conf) else 0

    fig = make_subplots(rows=1, cols=4, specs=[[{"type": "indicator"}] * 4])
    fig.add_trace(go.Indicator(
        mode="number", value=n,
        title={"text": "Records"}, number={"font": {"size": 44, "color": "#0D47A1"}}
    ), 1, 1)
    fig.add_trace(go.Indicator(
        mode="number+gauge",
        value=avg_conf * 100,
        title={"text": "OCR Confidence (avg)"},
        number={"suffix": "%", "font": {"size": 30}},
        gauge={"axis": {"range": [50, 100]}, "bar": {"color": "#26A69A"},
               "threshold": {"line": {"color": "red", "width": 3}, "value": min_conf * 100}},
    ), 1, 2)
    fig.add_trace(go.Indicator(
        mode="number+delta", value=review,
        title={"text": "Needs Review"},
        delta={"reference": 0, "increasing": {"color": "red"}},
        number={"font": {"size": 38, "color": "#E53935" if review else "#43A047"}},
    ), 1, 3)
    fig.add_trace(go.Indicator(
        mode="number+delta", value=bsm,
        title={"text": "Ballot Sum Mismatch"},
        delta={"reference": 0, "increasing": {"color": "red"}},
        number={"font": {"size": 38, "color": "#E53935" if bsm else "#43A047"}},
    ), 1, 4)
    fig.update_layout(height=210, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def chart_treemap_party(df: pd.DataFrame) -> go.Figure:
    pdf = df[df["ballot_kind"] == "party_list"].copy()
    party_cols = [c for c in pdf.columns if c.startswith("party_") and c.endswith("_votes")]
    totals = pdf[party_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum()
    totals = totals[totals > 0].sort_values(ascending=False)

    rows = []
    for col, val in totals.items():
        name = col.replace("party_", "").replace("_votes", "")
        rows.append({"party": name, "votes": int(val)})
    rdf = pd.DataFrame(rows)
    rdf["color"] = rdf["party"].map(lambda p: PARTY_COLORS.get(p, ""))

    fig = px.treemap(
        rdf, path=["party"], values="votes",
        color="votes", color_continuous_scale="Sunset",
        title="Treemap — ส่วนแบ่งคะแนนทุกพรรคในบัตรบัญชีรายชื่อ",
    )
    fig.update_traces(textinfo="label+value+percent root", root_color="white")
    fig.update_layout(height=500, margin=dict(l=10, r=10, t=70, b=10))
    return fig


def chart_unit_size_scatter(df: pd.DataFrame) -> go.Figure:
    """Scatter — size of polling unit vs winning margin (constituency)."""
    cdf = df[df["ballot_kind"] == "constituency"].copy()
    cand_cols = [f"candidate_{i}_votes" for i in range(1, 8)]
    cdf[cand_cols] = cdf[cand_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    sorted_votes = np.sort(cdf[cand_cols].values, axis=1)[:, ::-1]
    cdf["winner_votes"] = sorted_votes[:, 0]
    cdf["runner_up"] = sorted_votes[:, 1]
    cdf["margin"] = cdf["winner_votes"] - cdf["runner_up"]
    cdf["winner_cand"] = cdf[cand_cols].idxmax(axis=1).str.extract(r"(\d+)").astype(int)
    cdf["winner_party"] = cdf["winner_cand"].map(CONSTITUENCY_CANDIDATE_PARTIES).fillna("(ว่าง)")
    cdf["total_v"] = cdf[cand_cols].sum(axis=1)

    fig = px.scatter(
        cdf, x="total_v", y="margin",
        size="total_v", color="winner_party",
        color_discrete_map=PARTY_COLORS,
        hover_data={"polling_unit_id": True, "ตำบล": True, "station_id": True,
                    "winner_votes": True, "runner_up": True, "total_v": False},
        labels={"total_v": "คะแนนรวม (ขนาดหน่วย)", "margin": "ระยะห่างผู้ชนะ-ที่สอง"},
        title="ขนาดหน่วยเลือกตั้ง vs ระยะห่างผู้ชนะ",
    )
    fig.update_layout(height=460, plot_bgcolor="white", margin=dict(l=60, r=20, t=70, b=40))
    fig.update_yaxes(gridcolor="#eee")
    fig.update_xaxes(gridcolor="#eee")
    return fig


def build_top_table(df: pd.DataFrame) -> pd.DataFrame:
    cdf = df[df["ballot_kind"] == "constituency"].copy()
    cand_cols = [f"candidate_{i}_votes" for i in range(1, 8)]
    cdf[cand_cols] = cdf[cand_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    cdf["winner_cand"] = cdf[cand_cols].idxmax(axis=1).str.extract(r"(\d+)").astype(int)
    cdf["winner_party"] = cdf["winner_cand"].map(CONSTITUENCY_CANDIDATE_PARTIES)
    cdf["winner_votes"] = cdf[cand_cols].max(axis=1).astype(int)
    cdf["total_votes"] = cdf[cand_cols].sum(axis=1).astype(int)
    cdf["share"] = (cdf["winner_votes"] / cdf["total_votes"]).fillna(0)
    out = cdf[["ตำบล", "station_id", "winner_party", "winner_votes", "total_votes", "share",
               "good_ballots", "bad_ballots", "total_ballots", "ocr_confidence"]].copy()
    out["share"] = (out["share"] * 100).round(1)
    out["ocr_confidence"] = (pd.to_numeric(out["ocr_confidence"], errors="coerce") * 100).round(1)
    out = out.sort_values(["ตำบล", "station_id"])
    out.columns = ["ตำบล", "หน่วย", "พรรคผู้ชนะ", "คะแนนผู้ชนะ", "คะแนนรวม",
                   "%ส่วนแบ่ง", "บัตรดี", "บัตรเสีย", "บัตรทั้งหมด", "OCR %"]
    return out


# =============================================================================
# Renderer — assemble HTML
# =============================================================================

CSS = """
:root {
  --bg: #0f172a;
  --panel: #ffffff;
  --muted: #64748b;
  --accent: #FF6B35;
  --soft: #f1f5f9;
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Sarabun", "Noto Sans Thai", sans-serif;
  background: linear-gradient(180deg, #f8fafc 0%, #e2e8f0 100%);
  color: #0f172a;
}
.hero {
  background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f766e 100%);
  color: white;
  padding: 48px 32px 56px 32px;
  border-bottom: 4px solid var(--accent);
}
.hero h1 { margin: 0 0 8px 0; font-size: 36px; font-weight: 800; letter-spacing: -0.5px; }
.hero p { margin: 0; opacity: 0.85; font-size: 15px; }
.badge { display: inline-block; padding: 4px 12px; border-radius: 999px;
  background: rgba(255,107,53,0.2); color: var(--accent); font-size: 12px;
  font-weight: 600; margin-right: 8px; }
.container { max-width: 1320px; margin: 0 auto; padding: 24px; }
.grid { display: grid; gap: 20px; }
.grid-2 { grid-template-columns: repeat(2, 1fr); }
.card {
  background: var(--panel);
  border-radius: 14px;
  padding: 18px 20px;
  box-shadow: 0 6px 18px rgba(15,23,42,0.06);
  border: 1px solid #e2e8f0;
}
.card h2 { margin: 0 0 12px 0; font-size: 16px; font-weight: 700;
  color: #1e293b; padding-bottom: 8px; border-bottom: 2px solid var(--soft); }
.section-title { margin: 32px 0 12px 0; font-size: 20px; font-weight: 800;
  color: #0f172a; display: flex; align-items: center; gap: 12px; }
.section-title::before { content: ""; display: inline-block; width: 4px; height: 24px;
  background: var(--accent); border-radius: 2px; }
table.dt { width: 100%; border-collapse: collapse; font-size: 13px; }
table.dt th { background: #0f172a; color: white; padding: 10px 8px; text-align: left;
  font-weight: 600; position: sticky; top: 0; }
table.dt td { padding: 8px; border-bottom: 1px solid #e2e8f0; }
table.dt tbody tr:hover { background: #fff7ed; }
.footer { padding: 28px; text-align: center; color: var(--muted); font-size: 13px; }
.kpi-row { display: flex; flex-wrap: wrap; gap: 20px; margin-top: 18px; }
.kpi { background: rgba(255,255,255,0.1); border-left: 3px solid var(--accent);
  padding: 12px 18px; border-radius: 6px; min-width: 160px; }
.kpi .label { font-size: 11px; opacity: 0.7; text-transform: uppercase; letter-spacing: 0.5px; }
.kpi .value { font-size: 22px; font-weight: 700; margin-top: 4px; }
@media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
"""


def render_html(df: pd.DataFrame) -> str:
    constituency = df[df["ballot_kind"] == "constituency"]
    party_list = df[df["ballot_kind"] == "party_list"]

    n_units = constituency["polling_unit_id"].nunique()
    n_tambons = constituency["ตำบล"].nunique()

    cand_cols = [f"candidate_{i}_votes" for i in range(1, 8)]
    total_constituency = int(constituency[cand_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum().sum())
    party_cols = [c for c in party_list.columns if c.startswith("party_") and c.endswith("_votes")]
    total_pl = int(party_list[party_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum().sum())

    # winners
    cdfx = constituency.copy()
    cdfx[cand_cols] = cdfx[cand_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    overall = cdfx[cand_cols].sum().sort_values(ascending=False)
    top_cand = int(overall.index[0].split("_")[1])
    top_party = CONSTITUENCY_CANDIDATE_PARTIES.get(top_cand, "(ว่าง)")
    top_votes = int(overall.iloc[0])

    pl_totals = party_list[party_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum().sort_values(ascending=False)
    top_pl_party = pl_totals.index[0].replace("party_", "").replace("_votes", "")
    top_pl_votes = int(pl_totals.iloc[0])

    # Build figures
    figs = {
        "scorecard": chart_quality_scorecard(df),
        "constituency": chart_constituency_overview(df),
        "party_list": chart_party_list_top(df),
        "winner_per_tambon": chart_winner_per_tambon(df),
        "split_ticket": chart_split_ticket(df),
        "turnout": chart_turnout(df),
        "treemap": chart_treemap_party(df),
        "scatter": chart_unit_size_scatter(df),
        "heatmap": chart_unit_heatmap(df),
    }

    def to_html(fig, div_id):
        return fig.to_html(include_plotlyjs=False, full_html=False, div_id=div_id, config={"displaylogo": False})

    table_df = build_top_table(df)
    table_html = table_df.to_html(index=False, classes="dt", border=0, escape=False)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    constituency_label = CONSTITUENCY_NAME or "(ทุกเขต)"

    html = f"""<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="utf-8" />
<title>QA Dashboard — {constituency_label}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>{CSS}</style>
</head>
<body>

<div class="hero">
  <div class="container">
    <span class="badge">QA DASHBOARD</span>
    <span class="badge">OCR + Gemini Pipeline</span>
    <h1>ผลการเลือกตั้ง — {constituency_label}</h1>
    <p>วิเคราะห์จาก {n_units} หน่วยเลือกตั้ง ใน {n_tambons} ตำบล • อัปเดต {timestamp}</p>
    <div class="kpi-row">
      <div class="kpi"><div class="label">หน่วยเลือกตั้ง</div><div class="value">{n_units}</div></div>
      <div class="kpi"><div class="label">คะแนนรวม (เขต)</div><div class="value">{total_constituency:,}</div></div>
      <div class="kpi"><div class="label">คะแนนรวม (บัญชีรายชื่อ)</div><div class="value">{total_pl:,}</div></div>
      <div class="kpi"><div class="label">ผู้ชนะเขต #{top_cand}</div><div class="value">{top_party} ({top_votes:,})</div></div>
      <div class="kpi"><div class="label">ผู้ชนะ บช.</div><div class="value">{top_pl_party} ({top_pl_votes:,})</div></div>
    </div>
  </div>
</div>

<div class="container">

  <div class="card" style="margin-top:-30px; position:relative; z-index:2;">
    {to_html(figs['scorecard'], 'scorecard')}
  </div>

  <div class="section-title">ภาพรวมคะแนนผู้สมัครและพรรค</div>
  <div class="grid grid-2">
    <div class="card">{to_html(figs['constituency'], 'fig_constituency')}</div>
    <div class="card">{to_html(figs['party_list'], 'fig_partylist')}</div>
  </div>

  <div class="section-title">ลึกระดับตำบลและหน่วยเลือกตั้ง</div>
  <div class="card">{to_html(figs['winner_per_tambon'], 'fig_tambon')}</div>

  <div class="grid grid-2" style="margin-top: 20px;">
    <div class="card">{to_html(figs['turnout'], 'fig_turnout')}</div>
    <div class="card">{to_html(figs['scatter'], 'fig_scatter')}</div>
  </div>

  <div class="section-title">Split-Ticket Analysis — เลือกผู้สมัครเขตคนละพรรคกับบัญชีรายชื่อ</div>
  <div class="card">{to_html(figs['split_ticket'], 'fig_sankey')}</div>

  <div class="section-title">ส่วนแบ่งคะแนนรายพรรค (treemap)</div>
  <div class="card">{to_html(figs['treemap'], 'fig_treemap')}</div>

  <div class="section-title">Heatmap — ส่วนแบ่งผู้สมัครต่อหน่วย</div>
  <div class="card">{to_html(figs['heatmap'], 'fig_heatmap')}</div>

  <div class="section-title">ตารางสรุปทุกหน่วยเลือกตั้ง</div>
  <div class="card" style="max-height: 540px; overflow:auto;">
    {table_html}
  </div>

</div>

<div class="footer">
  Generated by <code>05_analysis/qa_dashboard.py</code> • Source: <code>data/cleaned/election_results_cleaned.csv</code>
</div>

</body>
</html>
"""
    return html


def main() -> None:
    df = load_data()
    html = render_html(df)
    out_path = OUT_DIR / "index.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Saved dashboard: {out_path}")
    print(f"  records: {len(df)}")
    print(f"  open with: file:///{out_path.as_posix()}")


if __name__ == "__main__":
    main()
