"""Generate high-DPI evidence-based charts for FIREGUARD ID v3 presentation."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.presentation.data_loader import BASELINE_FEATURES, PresentationContext

PALETTE = {
    "navy": "#0F172A",
    "slate": "#334155",
    "muted": "#64748B",
    "border": "#CBD5E1",
    "bg": "#F8FAFC",
    "fire": "#EA580C",
    "fire_dark": "#9A3412",
    "blue": "#0284C7",
    "blue_dark": "#0369A1",
    "green": "#16A34A",
    "amber": "#D97706",
    "red": "#DC2626",
    "purple": "#7C3AED",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.titlecolor": PALETTE["navy"],
            "axes.labelcolor": PALETTE["slate"],
            "xtick.color": PALETTE["slate"],
            "ytick.color": PALETTE["slate"],
        }
    )


def _chart_data_funnel(ctx: PresentationContext, out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={"width_ratios": [1.1, 1.0]})

    raw_n = ctx.data_quality["quality_audit"]["raw_record_count"]
    clipped_n = ctx.data_quality["quality_audit"]["clipped_record_count"]
    n_cells = ctx.imbalance_summary["n_cells"]
    n_active = ctx.imbalance_summary["n_active"]

    stages = [
        f"VIIRS Raw Indonesia\n({raw_n:,})",
        f"Riau Polygon Clipped\n({clipped_n:,})",
        f"Grid Intersect 0.1 deg\n({n_cells} sel)",
        f"Sel Aktif >=1 Hotspot\n({n_active} sel)",
    ]
    # Log-10 visual magnitude bars so 595k and 604 are both legible with exact labels
    vals_log = [np.log10(raw_n), np.log10(clipped_n), np.log10(n_cells), np.log10(n_active)]
    colors = [PALETTE["slate"], PALETTE["blue_dark"], PALETTE["fire"], PALETTE["green"]]
    y_pos = np.arange(len(stages))[::-1]
    bars = ax1.barh(y_pos, vals_log, color=colors, height=0.56, edgecolor="none")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(stages, fontsize=9.8, fontweight="bold")
    ax1.set_xlabel("Skala Log10 Jumlah Unit (Angka Aktual Di Label)", fontsize=9.5)
    ax1.set_title("Funnel Reduksi & Agregasi Spasial Data")
    ax1.set_xlim(0, max(vals_log) * 1.28)
    raw_labels = [f"{raw_n:,} baris", f"{clipped_n:,} titik (2.60%)", f"{n_cells} sel (89,875 km2)", f"{n_active} aktif | {n_cells - n_active} nol"]
    for bar, lbl in zip(bars, raw_labels):
        ax1.text(bar.get_width() + 0.12, bar.get_y() + bar.get_height() / 2, lbl, va="center", fontsize=9.2, fontweight="bold", color=PALETTE["navy"])

    # Source readiness status count bar
    src_items = list(ctx.sources_cfg["sources"].values())
    status_counts = pd.Series([s["status"] for s in src_items]).value_counts()
    order = ["AVAILABLE", "PARTIAL", "SYNTHETIC"]
    counts = [int(status_counts.get(k, 0)) for k in order]
    s_colors = [PALETTE["green"], PALETTE["amber"], PALETTE["red"]]
    x_pos = np.arange(len(order))
    s_bars = ax2.bar(x_pos, counts, color=s_colors, width=0.46)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(
        [
            "AVAILABLE\nVIIRS, GADM, ERA5\nCHIRPS, DEM",
            "PARTIAL\nMODIS, BIG KHG\nOSM Roads/Pos",
            "SYNTHETIC\nBPBD / Manggala\nAgni (OR Proxy)",
        ],
        fontsize=8.6,
        fontweight="bold",
    )
    ax2.set_ylabel("Jumlah Sumber Data (Total = 10 SRC)")
    ax2.set_ylim(0, max(counts) + 1.5)
    ax2.set_title("Status Kesiapan 10 Sumber Data (SRC-01..10)")
    for bar, c in zip(s_bars, counts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            c + 0.18,
            f"{c} SRC",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=11,
            color=PALETTE["navy"],
        )

    fig.tight_layout(pad=1.6)
    path = out_dir / "chart_01_data_funnel.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def _chart_transformation_skew(ctx: PresentationContext, out_dir: Path) -> Path:
    df_s = ctx.feature_stats_df.copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.1), gridspec_kw={"width_ratios": [1.05, 1.0]})

    short_labels = ["hotspot_density", "fire_days", "active_years\n(Tanpa log1p)", "frp_density"]
    x = np.arange(len(df_s))
    w = 0.35
    b1 = ax1.bar(x - w / 2, df_s["raw_skew"], width=w, color=PALETTE["fire"], label="Skewness Raw (Asli)")
    b2 = ax1.bar(x + w / 2, df_s["trans_skew"], width=w, color=PALETTE["blue_dark"], label="Skewness Post-Transform")
    ax1.axhline(1.0, color=PALETTE["green"], linestyle=":", linewidth=1.2, label="Ambang Skew Ringan (~1.0)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=9.3, fontweight="bold")
    ax1.set_ylabel("Sample Skewness (Pandas skew)")
    ax1.set_ylim(0, max(df_s["raw_skew"]) * 1.18)
    ax1.set_title("Reduksi Skewness Sebelum vs Sesudah log1p")
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)
    for bar in b1:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.25, f"{bar.get_height():.2f}", ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["fire_dark"])
    for bar in b2:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.25, f"{bar.get_height():.2f}", ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["blue_dark"])

    # Right panel: Boxplot comparison in StandardScaler z-space across all 4 matrix cols
    scaled_cols = [f"{c}_scaled" for c in BASELINE_FEATURES]
    bp = ax2.boxplot(
        [ctx.scaled_df[c].values for c in scaled_cols],
        tick_labels=["hotspot\n_scaled", "fire_days\n_scaled", "active_yrs\n_scaled", "frp_dens\n_scaled"],
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": ".", "markersize": 3.5, "alpha": 0.45, "markerfacecolor": PALETTE["fire"]},
    )
    box_colors = [PALETTE["blue"], PALETTE["blue_dark"], PALETTE["amber"], PALETTE["purple"]]
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    for med in bp["medians"]:
        med.set_color(PALETTE["navy"])
        med.set_linewidth(1.8)
    ax2.axhline(0.0, color=PALETTE["slate"], linestyle="--", linewidth=0.9)
    ax2.set_ylabel("Nilai Z-Score (Mean = 0, Std = 1)")
    ax2.set_title("Distribusi Input Akhir ke Model (853 x 4 Scaled)")

    fig.tight_layout(pad=1.6)
    path = out_dir / "chart_02_transformation_skew.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def _chart_eda_overview(ctx: PresentationContext, out_dir: Path) -> Path:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.8))

    years = [y for y, _ in ctx.annual_counts]
    ycnt = [c for _, c in ctx.annual_counts]
    bar_cols = [PALETTE["fire"] if c == max(ycnt) else PALETTE["blue_dark"] for c in ycnt]
    bars1 = ax1.bar([str(y) for y in years], ycnt, color=bar_cols, width=0.58)
    ax1.set_title("Tren Tahunan (2021-2025)", fontsize=11)
    ax1.set_ylabel("Jumlah Deteksi Clipped")
    ax1.set_ylim(0, max(ycnt) * 1.18)
    for b, v in zip(bars1, ycnt):
        ax1.text(b.get_x() + b.get_width() / 2, v + 80, f"{v:,}", ha="center", fontsize=8.8, fontweight="bold")

    months = [m for m, _ in ctx.monthly_counts]
    mcnt = [c for _, c in ctx.monthly_counts]
    m_cols = [PALETTE["fire"] if m in (2, 3, 7, 8, 9) else PALETTE["slate"] for m in months]
    bars2 = ax2.bar(months, mcnt, color=m_cols, width=0.68)
    ax2.set_xticks(months)
    ax2.set_title("Siklus Musiman Bimodal", fontsize=11)
    ax2.set_xlabel("Bulan (1 = Jan .. 12 = Des)")
    ax2.set_ylim(0, max(mcnt) * 1.18)
    peak_m = months[int(np.argmax(mcnt))]
    ax2.annotate(f"Puncak Bln {peak_m}\n({max(mcnt):,})", xy=(peak_m, max(mcnt)), xytext=(peak_m - 2.6, max(mcnt) * 1.03), arrowprops={"arrowstyle": "->", "color": PALETTE["navy"]}, fontsize=8.5, fontweight="bold", color=PALETTE["fire_dark"])

    # QA Confidence Breakdown
    conf = ctx.hotspots_clipped_df["confidence"].astype(str).str.lower().value_counts()
    labels_qa = ["Nominal (n)", "Low (l)", "High (h)"]
    vals_qa = [int(conf.get("n", 0) or conf.get("nominal", 0)), int(conf.get("l", 0) or conf.get("low", 0)), int(conf.get("h", 0) or conf.get("high", 0))]
    q_cols = [PALETTE["blue"], PALETTE["amber"], PALETTE["fire"]]
    y_q = np.arange(len(labels_qa))[::-1]
    b3 = ax3.barh(y_q, vals_qa, color=q_cols, height=0.52)
    ax3.set_yticks(y_q)
    ax3.set_yticklabels(labels_qa, fontsize=9.5, fontweight="bold")
    ax3.set_title("QA Confidence & Moran's I", fontsize=11)
    ax3.set_xlim(0, max(vals_qa) * 1.28)
    tot = sum(vals_qa)
    for b, v in zip(b3, vals_qa):
        ax3.text(v + 250, b.get_y() + b.get_height() / 2, f"{v:,} ({100*v/tot:.1f}%)", va="center", fontsize=8.8, fontweight="bold")
    ax3.text(0.55, 0.16, "Global Moran's I = 0.2020\n(Autokorelasi spasial positif)", transform=ax3.transAxes, fontsize=8.8, fontweight="bold", bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFF7ED", "edgecolor": PALETTE["fire"]})

    fig.tight_layout(pad=1.4)
    path = out_dir / "chart_03_eda_overview.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def _chart_imbalance_pareto(ctx: PresentationContext, out_dir: Path) -> Path:
    cp = ctx.cluster_profiles_df
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.1), gridspec_kw={"width_ratios": [1.2, 0.9]})

    # Left: Compare Cell Share (%) vs Hotspot Share (%) across K-Means & HDBSCAN Noise
    km = cp[cp["model"] == "K-Means (k=3)"].copy()
    km_labels = {1: "K-Means C1\n(Low/Zero)", 0: "K-Means C0\n(Moderate)", 2: "K-Means C2\n(High/Chronic)"}
    km["order"] = km["cluster_id"].map({1: 0, 0: 1, 2: 2})
    km = km.sort_values("order")

    hdb_noise = cp[(cp["model"] == "HDBSCAN") & (cp["is_noise"] == True)].iloc[0]  # noqa: E712
    dec_high = cp[(cp["model"] == "DEC (k=3)") & (cp["cluster_id"] == 2)].iloc[0]

    cats = [km_labels[cid] for cid in km["cluster_id"]] + ["HDBSCAN\nNoise (-1)", "DEC C2\n(High)"]
    cell_pcts = list(km["cell_share_pct"]) + [float(hdb_noise["cell_share_pct"]), float(dec_high["cell_share_pct"])]
    spot_pcts = list(km["hotspot_share_pct"]) + [float(hdb_noise["hotspot_share_pct"]), float(dec_high["hotspot_share_pct"])]

    x = np.arange(len(cats))
    w = 0.39
    b1 = ax1.bar(x - w / 2, cell_pcts, width=w, color=PALETTE["blue"], label="% Jumlah Sel Grid (Total 853)")
    b2 = ax1.bar(x + w / 2, spot_pcts, width=w, color=PALETTE["fire"], label="% Total Hotspot (Total 15,510)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("Persentase (%)")
    ax1.set_ylim(0, 95)
    ax1.set_title("Ketimpangan Ekstrem: Proporsi Sel vs Konsentrasi Hotspot")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", fontsize=7.4, fontweight="bold", color=PALETTE["blue_dark"])
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", fontsize=7.4, fontweight="bold", color=PALETTE["fire_dark"])

    # Right: Priority Tiers + Zero-inflation bar
    tier_map = {
        "Tier 1 (Critical Priority - Top 10%)": ("Tier 1 (Top 10%)", PALETTE["red"]),
        "Tier 2 (High Priority - Top 10-25%)": ("Tier 2 (10-25%)", PALETTE["fire"]),
        "Tier 3 (Elevated Priority - Top 25-50%)": ("Tier 3 (25-50%)", PALETTE["amber"]),
        "Tier 4 (Baseline Monitoring - Bottom 50%)": ("Tier 4 (Bottom 50%)", PALETTE["slate"]),
    }
    t_names, t_vals, t_cols = [], [], []
    for k, (lbl, col) in tier_map.items():
        t_names.append(lbl)
        t_vals.append(int(ctx.imbalance_summary["tier_counts"].get(k, 0)))
        t_cols.append(col)
    y_t = np.arange(len(t_names))[::-1]
    bt = ax2.barh(y_t, t_vals, color=t_cols, height=0.55)
    ax2.set_yticks(y_t)
    ax2.set_yticklabels(t_names, fontsize=9.2, fontweight="bold")
    ax2.set_xlim(0, max(t_vals) * 1.25)
    ax2.set_title("Ketidakseimbangan Tier Prioritas (853 Sel)")
    ax2.set_xlabel("Jumlah Sel Grid")
    for b, v in zip(bt, t_vals):
        ax2.text(v + 8, b.get_y() + b.get_height() / 2, f"{v} sel ({100*v/853:.1f}%)", va="center", fontsize=8.8, fontweight="bold")

    fig.tight_layout(pad=1.5)
    path = out_dir / "chart_04_imbalance_pareto.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def _chart_model_comparison_tradeoff(ctx: PresentationContext, out_dir: Path) -> Path:
    df_mc = ctx.model_comparison_df.copy()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.4, 4.0))

    models = ["K-Means\n(k=3)", "HDBSCAN\n(Non-Noise)", "DEC/IDEC\n(Feature)"]
    sil = list(df_mc["silhouette_feature"])
    seed_ari = list(df_mc["multi_seed_mean_ari"])
    spat_ari = list(df_mc["spatial_fold_mean_ari"])

    x = np.arange(len(models))
    w = 0.25
    b1 = ax1.bar(x - w, sil, width=w, color=PALETTE["blue_dark"], label="Silhouette (Feat)")
    b2 = ax1.bar(x, seed_ari, width=w, color=PALETTE["green"], label="Stability ARI")
    b3 = ax1.bar(x + w, spat_ari, width=w, color=PALETTE["fire"], label="Spatial LOQO ARI")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9.0, fontweight="bold")
    ax1.set_ylim(0, 1.18)
    ax1.set_title("Performa & Stabilitas Lintas Model", fontsize=11)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True)
    for grp in (b1, b2, b3):
        for b in grp:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", fontsize=7.5, fontweight="bold")

    # Middle: K-Means k=2..8 Composite vs Min Cluster Share Gate
    cand = pd.DataFrame(ctx.kmeans_exp["selection"]["candidate_scores"])
    c_cols = [PALETTE["fire"] if int(k) == 3 else (PALETTE["blue"] if bool(ok) else "#CBD5E1") for k, ok in zip(cand["k"], cand["balance_eligible"])]
    bk = ax2.bar(cand["k"].astype(str), cand["total_score_with_parsimony"], color=c_cols, width=0.58)
    ax2.set_title("K-Means Tuning (Merah: k=3)", fontsize=11)
    ax2.set_xlabel("Jumlah Cluster (k) | Abu: Gagal Balance <5%")
    ax2.set_ylabel("Composite Multi-Criteria Score")
    ax2.set_ylim(0, 1.08)
    for b, v in zip(bk, cand["total_score_with_parsimony"]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8.0, fontweight="bold")

    # Right: DEC Tradeoff (Latent Sil vs Recon MSE across Opt/Ablation configs)
    opts = ctx.dec_exp["optimization_experiments"]
    o_names = ["Baseline\n(lr5e-4, g=0.1)", "High LR\n(lr1e-3, g=0.1)", "Pure KL\n(g=0.0 Collapse)"]
    lat_sil = [float(o["silhouette_latent"]) for o in opts]
    feat_sil = [float(o["silhouette_feature"]) for o in opts]
    mse = [float(o["final_recon_mse"]) for o in opts]

    xo = np.arange(len(o_names))
    w2 = 0.28
    ax3.bar(xo - w2 / 2, feat_sil, width=w2, color=PALETTE["blue_dark"], label="Feature Sil")
    ax3.bar(xo + w2 / 2, lat_sil, width=w2, color=PALETTE["purple"], label="Latent Sil")
    ax3_r = ax3.twinx()
    ax3_r.plot(xo, mse, color=PALETTE["red"], marker="o", linewidth=2.2, markersize=7, label="Recon MSE (Kanan)")
    ax3.set_xticks(xo)
    ax3.set_xticklabels(o_names, fontsize=8.3, fontweight="bold")
    ax3.set_ylim(0, 1.15)
    ax3_r.set_ylim(0, max(mse) * 1.28)
    ax3.set_title("DEC: Latent Sil vs Recon MSE", fontsize=11)
    ax3.set_ylabel("Silhouette Score")
    ax3_r.set_ylabel("Reconstruction MSE", color=PALETTE["red"])
    ax3.legend(loc="upper left", fontsize=7.5)
    for i, mval in enumerate(mse):
        y_off = mval + 0.12 if mval > 0.5 else mval + 0.08
        ax3_r.text(
            i,
            y_off,
            f"MSE={mval:.3f}",
            ha="center",
            fontsize=7.8,
            fontweight="bold",
            color=PALETTE["red"],
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": PALETTE["red"], "alpha": 0.9},
        )

    fig.tight_layout(pad=1.4)
    path = out_dir / "chart_05_model_comparison_tradeoff.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def _chart_m6_pareto(ctx: PresentationContext, out_dir: Path) -> Path:
    df_p = ctx.m6_pareto_df.sort_values("budget_million_idr")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.0))

    b_b = df_p["budget_million_idr"] / 1000.0
    ax1.plot(b_b, df_p["regional_demand_served_pct"], marker="o", linewidth=2.4, color=PALETTE["blue_dark"], label="MILP Regional Demand Served (%)")
    ax1.plot(b_b, df_p["baseline_regional_demand_served_pct"], marker="s", linestyle="--", linewidth=1.8, color=PALETTE["muted"], label="Baseline Naive Uniform (%)")
    ax1.plot(b_b, df_p["rapid_35km_coverage_pct"], marker="^", linewidth=2.2, color=PALETTE["fire"], label="MILP Rapid <=35 km Coverage (%)")
    ax1.axvline(35.0, color=PALETTE["green"], linestyle=":", linewidth=1.6)
    ax1.text(35.8, 45, "Sweet Spot:\n35 Miliar (+40.7 pts)", fontsize=8.8, fontweight="bold", color=PALETTE["green"])
    ax1.set_xlabel("Anggaran Skenario (Miliar IDR - SYNTHETIC_SCENARIO)")
    ax1.set_ylabel("Cakupan Prioritas (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("M6 Budget Pareto Tradeoff: Cakupan vs Biaya")
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True)
    for xv, yv in zip(b_b, df_p["regional_demand_served_pct"]):
        ax1.text(xv, yv + 2.8, f"{yv:.1f}%", ha="center", fontsize=8.2, fontweight="bold", color=PALETTE["blue_dark"])

    # Right: M1 Sweep p=5..15
    df_m1 = ctx.m1_sweep_df.sort_values("p_bases")
    p_x = df_m1["p_bases"].astype(str)
    w = 0.36
    idx = np.arange(len(p_x))
    b_p = ax2.bar(idx - w / 2, df_m1["covered_priority_pct"], width=w, color=PALETTE["fire"], label="Priority Covered <=35 km (%)")
    b_t1 = ax2.bar(idx + w / 2, df_m1["tier1_covered_radius_pct"], width=w, color=PALETTE["red"], label="Tier-1 Kritis <=35 km (%)")
    ax2.set_xticks(idx)
    ax2.set_xticklabels([f"p={p}" for p in p_x], fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Cakupan (%)")
    ax2.set_ylim(0, 82)
    ax2.set_title("M1 Base Location Sweep (Radius 35 km Proxy)")
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)
    for b in b_p:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["fire_dark"])
    for b in b_t1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["red"])

    fig.tight_layout(pad=1.5)
    path = out_dir / "chart_06_m6_pareto_curve.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def _chart_error_concentration(ctx: PresentationContext, out_dir: Path) -> Path:
    err = ctx.error_summary
    folds = pd.DataFrame(err["fold_rows"])
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.4, 4.0))

    # Panel 1: LOQO Transfer ARI by Quadrant
    x = np.arange(len(folds))
    w = 0.34
    b1 = ax1.bar(x - w / 2, folds["km_transfer_ari"], width=w, color=PALETTE["blue_dark"], label="K-Means Transfer ARI")
    b2 = ax1.bar(x + w / 2, folds["dec_transfer_ari"], width=w, color=PALETTE["fire"], label="DEC Transfer ARI")
    ax1.set_xticks(x)
    ax1.set_xticklabels(folds["block"], fontsize=9.8, fontweight="bold")
    ax1.set_ylim(0.65, 1.06)
    ax1.set_title("Generalisasi Spasial LOQO per Kuadran")
    ax1.set_ylabel("Transfer ARI vs Full Model")
    ax1.legend(loc="lower left", fontsize=8.0)
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006, f"{b.get_height():.3f}", ha="center", fontsize=7.8, fontweight="bold")
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006, f"{b.get_height():.3f}", ha="center", fontsize=7.8, fontweight="bold", color=PALETTE["fire_dark"])

    # Panel 2: Divergent Cells (108 total) by Spatial Block
    div_pct = 100.0 * folds["divergent_cells"] / folds["total_cells"]
    cols2 = [PALETTE["red"] if d == folds["divergent_cells"].max() else PALETTE["amber"] for d in folds["divergent_cells"]]
    bd = ax2.bar(folds["block"], folds["divergent_cells"], color=cols2, width=0.52)
    ax2.set_title(f"Sebaran {err['n_divergent']} Sel Divergen KM vs DEC")
    ax2.set_ylabel("Jumlah Sel Berbeda Kelas")
    ax2.set_ylim(0, max(folds["divergent_cells"]) * 1.26)
    for b, cnt, pct in zip(bd, folds["divergent_cells"], div_pct):
        ax2.text(b.get_x() + b.get_width() / 2, cnt + 0.8, f"{cnt} sel\n({pct:.1f}%)", ha="center", fontsize=8.5, fontweight="bold")

    # Panel 3: Boundary Margin & Confidence Signature
    metrics_lbl = ["Mean KM\nMargin", "Mean DEC\nConfidence"]
    div_vals = [err["div_mean_km_margin"], err["div_mean_dec_conf"]]
    agr_vals = [err["agree_mean_km_margin"], err["agree_mean_dec_conf"]]
    xm = np.arange(len(metrics_lbl))
    b_a = ax3.bar(xm - w / 2, agr_vals, width=w, color=PALETTE["green"], label=f"Sepakat ({err['n_agree']} sel)")
    b_d = ax3.bar(xm + w / 2, div_vals, width=w, color=PALETTE["red"], label=f"Divergen ({err['n_divergent']} sel)")
    ax3.set_xticks(xm)
    ax3.set_xticklabels(metrics_lbl, fontsize=9.5, fontweight="bold")
    ax3.set_ylim(0, 2.05)
    ax3.set_title("Bukti Kuantitatif: Salah di Zona Batas")
    ax3.legend(loc="upper right", fontsize=8.0)
    for b in b_a:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{b.get_height():.3f}", ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["green"])
    for b in b_d:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{b.get_height():.3f}", ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["red"])

    fig.tight_layout(pad=1.4)
    path = out_dir / "chart_07_error_concentration.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def generate_all_assets(ctx: PresentationContext, out_dir: Path) -> Dict[str, Path]:
    """Generate fresh high-DPI slide charts and mirror key authentic screenshots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _apply_style()

    assets: Dict[str, Path] = {
        "funnel": _chart_data_funnel(ctx, out_dir),
        "transform": _chart_transformation_skew(ctx, out_dir),
        "eda": _chart_eda_overview(ctx, out_dir),
        "imbalance": _chart_imbalance_pareto(ctx, out_dir),
        "model_comp": _chart_model_comparison_tradeoff(ctx, out_dir),
        "pareto": _chart_m6_pareto(ctx, out_dir),
        "errors": _chart_error_concentration(ctx, out_dir),
    }

    curated_sources = {
        "map_eda": ctx.repo_root / "reports/eda/eda_5_spatial_density_moran.png",
        "map_clusters": ctx.repo_root / "reports/clustering/spatial_clusters_comparison.png",
        "app_p12": ctx.repo_root / "docs/assets/readme/app_p12_3d_simulator.png",
        "app_p09": ctx.repo_root / "docs/assets/readme/app_p09_map_explorer.png",
        "fig_or_map": ctx.repo_root / "docs/assets/readme/fig_11b_optimized_infrastructure_map.png",
    }
    for key, src_path in curated_sources.items():
        if src_path.exists():
            dst = out_dir / f"ref_{key}.png"
            shutil.copy2(src_path, dst)
            assets[key] = dst

    return assets
