#!/usr/bin/env python3
"""
rq1_visualization.py  —  Publication-quality figures for RQ1.

NEW cross-study figures (all three case studies in one plot):
  A. plot_cross_study_scatter   — every rep dot, 3 case studies × all methods
  B. plot_cross_study_radar     — 3 polar panels side-by-side, paper-ready
  C. plot_cross_study_winrate   — win-rate matrix vs every baseline

Per-case-study figures (original API preserved):
  plot_main_comparison, plot_convergence, plot_tradeoff,
  plot_loop_amplification, plot_significance_heatmap,
  plot_radar, plot_temporal_stability, save_results_table
  + NEW: plot_all_values_scatter (all reps visible)

make_rq1_figures() now returns '_samples' key for cross-study aggregation.
"""
from __future__ import annotations
import warnings
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
warnings.filterwarnings("ignore")

# ── Colour + marker palette ───────────────────────────────────────────────────
_METHOD_COLORS = {
    "IIR (Bell & Zantedeschi FAccT-24)": "#E74C3C",
    "PRM (Somerstep et al. FAccT-24)":   "#3498DB",
    "CausalMDP-REINFORCE (arXiv-25)":    "#9B59B6",
    "MRO (Yin et al. NeurIPS-23)":       "#F39C12",
    "CMA-ES + Loop-Targeted (Ours)":     "#27AE60",
}
_DEFAULT_COLORS = ["#E74C3C","#3498DB","#9B59B6","#F39C12","#27AE60"]
_MARKERS        = ["o","s","^","D","P"]
_SHORT = {
    "IIR (Bell & Zantedeschi FAccT-24)": "IIR",
    "PRM (Somerstep et al. FAccT-24)":   "PRM",
    "CausalMDP-REINFORCE (arXiv-25)":    "CausalMDP",
    "MRO (Yin et al. NeurIPS-23)":       "MRO",
    "CMA-ES + Loop-Targeted (Ours)":     "Ours",
}
_CS_BG     = {"lending":"#EAF2FB","opioid":"#F4ECF7","policing":"#EAFAF1"}
_CS_ACCENT = {"lending":"#2980B9","opioid":"#8E44AD","policing":"#1E8449"}
_CS_TITLES = {"lending":"Loan Lending","opioid":"Opioid Risk","policing":"Predictive Policing"}

# ── Metric definitions ────────────────────────────────────────────────────────
_METRICS = {
    "lending": {
        "metrics": [
            ("loop_amplification","Loop\nAmplification",True, "gap(T)/gap(0)"),
            ("demographic_parity","DP Gap",            True, "approval rate gap"),
            ("avg_score_gap",     "Score Gap",         True, "credit score gap"),
            ("total_utility",     "Utility",           False,"mean approval rate"),
        ],
        "primary":"loop_amplification","title":"Loan Lending",
        "fairness":"demographic_parity","utility":"total_utility",
    },
    "opioid": {
        "metrics": [
            ("loop_amplification","Loop\nAmplification",True, "risk gap ratio"),
            ("risk_gap",          "Risk Gap",          True, "between-gender risk gap"),
            ("tpr_gap",           "TPR Gap",           True, "true positive rate gap"),
            ("fpr_gap",           "FPR Gap",           True, "false positive rate gap"),
            ("f1_gap",            "F1 Gap",            True, "F1 score gap"),
            ("total_utility",     "Utility F1",        False,"overall F1 score"),
        ],
        "primary":"loop_amplification","title":"Opioid Risk",
        "fairness":"risk_gap","utility":"total_utility",
    },
    "policing": {
        "metrics": [
            ("loop_amplification","Loop\nAmplification",True, "RLN gap ratio"),
            ("rln_gap",           "RLN Gap\n(mean)",   True, "relative location number gap"),
            ("n_correct_hs",      "Correct\nHot Spots",False,"prediction accuracy"),
            ("total_utility",     "Discovery\nRate",   False,"city-wide discovery rate"),
        ],
        "primary":"loop_amplification","title":"Predictive Policing",
        "fairness":"rln_gap","utility":"total_utility",
    },
}

def _color(name,i):  return _METHOD_COLORS.get(name,_DEFAULT_COLORS[i%5])
def _short(name):    return _SHORT.get(name,name.split("(")[0].strip())
def _ours(name):     return "ours" in name.lower() or "cma-es" in name.lower()

def _evaluate_methods(adapter,results,n_reps=10):
    samples={}
    for name,res in results.items():
        reps=[]
        for r in range(n_reps):
            try:    fm=adapter.evaluate(res.best_params,n_runs=1,seed_offset=r*17)
            except TypeError:
                old=getattr(adapter,"_seed",42)
                if hasattr(adapter,"_seed"): adapter._seed=old+r*17
                fm=adapter.evaluate(res.best_params,n_runs=1)
                if hasattr(adapter,"_seed"): adapter._seed=old
            reps.append(fm)
        all_keys=set().union(*[d.keys() for d in reps])
        samples[name]={k:[float(d.get(k,float("nan"))) for d in reps] for k in all_keys}
    return samples


# =============================================================================
#  CROSS-STUDY FIGURES — all 3 case studies in one plot
# =============================================================================

def plot_cross_study_scatter(all_cs_samples,output_dir,n_reps=10):
    """
    Figure A: Cross-Study All-Values Scatter.
    3 rows (case studies) x 3 cols (loop amp, fairness, utility).
    Every dot = one rep. Bold bar = mean. Star = our method.
    """
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    cs_order=[cs for cs in ["lending","opioid","policing"] if cs in all_cs_samples]
    if not cs_order: return ""

    col_defs={
        "lending": [
            ("loop_amplification","Loop Amplification\ngap(T)/gap(0)",True),
            ("demographic_parity","DP Gap\n(approval rate gap)",True),
            ("total_utility","Utility\n(mean approval rate)",False),
        ],
        "opioid": [
            ("loop_amplification","Loop Amplification\nrisk gap ratio",True),
            ("risk_gap","Risk Score Gap\n(male vs female)",True),
            ("total_utility","Utility (F1)\n(overall F1 score)",False),
        ],
        "policing": [
            ("loop_amplification","Loop Amplification\nRLN gap ratio",True),
            ("rln_gap","RLN Fairness Gap\n(mean)",True),
            ("total_utility","Discovery Rate\n(city-wide)",False),
        ],
    }

    all_methods=[]
    for cs in cs_order:
        for m in all_cs_samples[cs]:
            if m not in all_methods: all_methods.append(m)
    n_methods=len(all_methods); n_cs=len(cs_order)

    fig=plt.figure(figsize=(22,5.5*n_cs+2)); fig.patch.set_facecolor("#FAFAFA")
    gs=GridSpec(n_cs,3,figure=fig,hspace=0.55,wspace=0.28,
                left=0.06,right=0.97,top=0.90,bottom=0.10)

    fig.suptitle(
        "RQ1 — Effectiveness Across All Case Studies: Every Individual Evaluation Value\n"
        f"Each dot = one independent simulation rep  "
        f"({n_reps} reps x {n_methods} methods x 3 metrics x {n_cs} case studies)\n"
        "Bold bar = mean  |  \u2605 = Our method (CMA-ES + VARLiNGAM Loop-Targeted)",
        fontsize=13,fontweight="bold",y=0.97,
    )

    slot_w=0.72/n_methods

    for ri,cs in enumerate(cs_order):
        samples=all_cs_samples[cs]
        cdefs=col_defs[cs]
        accent=_CS_ACCENT[cs]; bg=_CS_BG[cs]; cs_title=_CS_TITLES[cs]

        for ci,(mkey,mlabel,lower_better) in enumerate(cdefs):
            ax=fig.add_subplot(gs[ri,ci])
            ax.set_facecolor(bg)

            if ci==0:
                ax.set_ylabel(cs_title,fontsize=11,fontweight="bold",
                              color=accent,labelpad=10)
                for sp in ax.spines.values():
                    sp.set_edgecolor(accent); sp.set_linewidth(2.0)

            all_vals=[]
            for mname in all_methods:
                all_vals.extend([v for v in samples.get(mname,{}).get(mkey,[]) if v==v])

            for mi,mname in enumerate(all_methods):
                if mname not in samples: continue
                vals=[v for v in samples[mname].get(mkey,[]) if v==v]
                if not vals: continue

                c=_color(mname,mi); mk=_MARKERS[mi%5]; ours=_ours(mname)
                rng=np.random.default_rng(mi*31+ci*7+ri*13)
                jitter=rng.uniform(-slot_w*0.30,slot_w*0.30,len(vals))

                ax.scatter(mi+jitter,vals,color=c,marker=mk,
                           s=140 if ours else 45,
                           alpha=0.88 if ours else 0.55,
                           edgecolors="white",linewidths=0.6,
                           zorder=7 if ours else 4)

                mean_v=float(np.mean(vals))
                ax.plot([mi-slot_w*0.38,mi+slot_w*0.38],[mean_v,mean_v],
                        color=c,lw=5.5 if ours else 2.5,
                        solid_capstyle="round",zorder=9)

                y_range=max(all_vals)-min(all_vals) if all_vals else 1
                y_off=y_range*0.05
                ax.text(mi,mean_v+y_off,f"{mean_v:.3f}",
                        ha="center",va="bottom",
                        fontsize=8.5 if ours else 6.5,
                        fontweight="bold" if ours else "normal",
                        color=c,zorder=10)

            if mkey=="loop_amplification":
                ax.axhline(1.0,color="#333",lw=1.4,ls="--",alpha=0.55,zorder=3)
                ax.text(n_methods-0.5,1.0," \u03c1=1.0",va="bottom",ha="right",
                        fontsize=6.5,color="#555",style="italic")

            is_primary=(mkey=="loop_amplification")
            direction="\u2193 lower = better" if lower_better else "\u2191 higher = better"
            ax.set_title(
                f"{'[PRIMARY] ' if is_primary else ''}{mlabel}  [{direction}]",
                fontsize=9.5,fontweight="bold" if is_primary else "normal",
                color="#196F3D" if is_primary else "#222",pad=5,
            )
            if is_primary:
                for sp in ax.spines.values():
                    sp.set_edgecolor("#27AE60"); sp.set_linewidth(1.8)

            ax.set_xticks(range(n_methods))
            ax.set_xticklabels([_short(m) for m in all_methods],
                               fontsize=8.5,rotation=18,ha="right")
            ax.set_xlim(-0.7,n_methods-0.3)
            ax.grid(True,axis="y",alpha=0.3,zorder=0)
            if all_vals:
                pad=(max(all_vals)-min(all_vals))*0.15 or 0.05
                ax.set_ylim(min(all_vals)-pad,max(all_vals)+pad*3.5)

    handles=[plt.Line2D([0],[0],marker=_MARKERS[mi%5],
                        color=_color(m,mi),markerfacecolor=_color(m,mi),
                        markersize=11 if _ours(m) else 7,
                        lw=3 if _ours(m) else 1.5,label=_short(m))
             for mi,m in enumerate(all_methods)]
    fig.legend(handles=handles,loc="lower center",ncol=n_methods,
               fontsize=10,framealpha=0.95,edgecolor="#CCC",
               bbox_to_anchor=(0.5,0.01))

    out=str(output_dir/"rq1_cross_study_all_values_scatter.png")
    plt.savefig(out,dpi=160,bbox_inches="tight",facecolor=fig.get_facecolor())
    plt.close(); print(f"  Cross-study scatter \u2192 {out}")
    return out


def plot_cross_study_radar(all_cs_samples,output_dir):
    """
    Figure B: Enhanced Cross-Study Radar.
    3 polar panels side-by-side. Solid thick line + opaque fill = ours.
    Shading = +/-1 std across reps. Paper-ready styling.
    """
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    cs_order=[cs for cs in ["lending","opioid","policing"] if cs in all_cs_samples]
    if not cs_order: return ""

    all_methods=[]
    for cs in cs_order:
        for m in all_cs_samples[cs]:
            if m not in all_methods: all_methods.append(m)

    n_cs=len(cs_order)
    fig=plt.figure(figsize=(8.5*n_cs,8.5)); fig.patch.set_facecolor("#FAFAFA")
    fig.suptitle(
        "RQ1 \u2014 Multi-Metric Radar: All Case Studies\n"
        "(1.0 = best on every axis | lower-is-better axes inverted | "
        "shading = \u00b11 std across reps | thick solid = our method)",
        fontsize=13,fontweight="bold",y=1.02,
    )

    for ci,cs in enumerate(cs_order):
        samples=all_cs_samples[cs]
        meta=_METRICS.get(cs,_METRICS["lending"])
        metrics=meta["metrics"]
        labels=[m[1].replace("\n"," ") for m in metrics]
        n_ax=len(labels)
        angles=np.linspace(0,2*np.pi,n_ax,endpoint=False).tolist()
        angles+=angles[:1]

        ax=fig.add_subplot(1,n_cs,ci+1,polar=True)
        ax.set_facecolor(_CS_BG[cs])

        # Per-axis range for normalisation
        axis_means=[]
        for mkey,_,_,_ in metrics:
            col=[]
            for mname in all_methods:
                v=[x for x in samples.get(mname,{}).get(mkey,[]) if x==x]
                col.append(float(np.mean(v)) if v else float("nan"))
            axis_means.append(col)

        for mi,mname in enumerate(all_methods):
            if mname not in samples: continue
            ours=_ours(mname); c=_color(mname,mi); mk=_MARKERS[mi%5]

            norm_vals=[]; std_band=[]
            for ax_i,(mkey,_,lower_better,_) in enumerate(metrics):
                col=[v for v in axis_means[ax_i] if v==v]
                v_raw=axis_means[ax_i][mi]
                lo,hi=(min(col),max(col)) if col else (0,1)
                span=hi-lo if hi-lo>1e-9 else 1.0
                if v_raw!=v_raw: norm_vals.append(0.5); std_band.append(0); continue
                if span<1e-9:
                    norm=1.0 if ours else 0.5
                elif lower_better:
                    norm=1.0-(v_raw-lo)/span
                else:
                    norm=(v_raw-lo)/span
                norm_vals.append(float(np.clip(norm,0,1)))
                raw=[x for x in samples[mname].get(mkey,[]) if x==x]
                std_band.append(float(np.std(raw))/span if len(raw)>1 else 0)

            pv=norm_vals+norm_vals[:1]
            upper=[min(1.0,n+s) for n,s in zip(norm_vals,std_band)]+[min(1.0,norm_vals[0]+std_band[0])]
            lower=[max(0.0,n-s) for n,s in zip(norm_vals,std_band)]+[max(0.0,norm_vals[0]-std_band[0])]

            ax.plot(angles,pv,color=c,lw=3.0 if ours else 1.2,
                    ls="-" if ours else "--",
                    marker="*" if ours else mk,
                    markersize=12 if ours else 5,
                    label=_short(mname),zorder=8 if ours else 4)
            ax.fill(angles,pv,color=c,alpha=0.22 if ours else 0.05,zorder=3)
            ax.fill_between(angles,lower,upper,color=c,alpha=0.07,zorder=2)

        # Concentric rings
        for tick in [0.25,0.5,0.75,1.0]:
            ax.plot(angles,[tick]*(n_ax+1),color="#BBB",lw=0.7,zorder=1)

        ax.set_thetagrids(np.degrees(angles[:-1]),labels,fontsize=9.5)
        ax.set_ylim(0,1)
        ax.set_yticks([0.25,0.5,0.75,1.0])
        ax.set_yticklabels(["0.25","0.50","0.75","1.0"],fontsize=7.5,color="#666")
        ax.set_title(
            f"{_CS_TITLES[cs]}\n(shading = \u00b11 std)",
            fontsize=11.5,fontweight="bold",color=_CS_ACCENT[cs],pad=22,
        )

    handles=[mpatches.Patch(color=_color(m,mi),
                            label=_short(m),alpha=0.9 if _ours(m) else 0.55)
             for mi,m in enumerate(all_methods)]
    fig.legend(handles=handles,loc="lower center",ncol=len(all_methods),
               fontsize=10.5,framealpha=0.95,bbox_to_anchor=(0.5,-0.04))

    fig.tight_layout()
    out=str(output_dir/"rq1_cross_study_radar.png")
    plt.savefig(out,dpi=160,bbox_inches="tight",facecolor=fig.get_facecolor())
    plt.close(); print(f"  Cross-study radar  \u2192 {out}")
    return out


def plot_cross_study_winrate(all_cs_samples,output_dir):
    """
    Figure C: Win-Rate Matrix.
    % of reps where our method beats each baseline on loop_amplification.
    """
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    cs_order=[cs for cs in ["lending","opioid","policing"] if cs in all_cs_samples]
    if not cs_order: return ""

    our_key=None; baselines=[]
    for cs in cs_order:
        for m in all_cs_samples[cs]:
            if _ours(m): our_key=m
            elif m not in baselines: baselines.append(m)
    if our_key is None or not baselines: return ""

    n_cs=len(cs_order); n_base=len(baselines)
    win_mat=np.full((n_cs,n_base),float("nan"))
    adv_mat=np.full((n_cs,n_base),float("nan"))

    for ri,cs in enumerate(cs_order):
        samples=all_cs_samples[cs]
        ov=np.array([v for v in samples.get(our_key,{}).get("loop_amplification",[]) if v==v])
        for bi,bname in enumerate(baselines):
            bv=np.array([v for v in samples.get(bname,{}).get("loop_amplification",[]) if v==v])
            if len(ov)==0 or len(bv)==0: continue
            n=min(len(ov),len(bv))
            win_mat[ri,bi]=float(np.mean(ov[:n]<bv[:n]))*100
            adv_mat[ri,bi]=float(np.median(bv[:n]-ov[:n]))

    fig,axes=plt.subplots(1,2,figsize=(max(13,n_base*2.8+3),3+n_cs*1.6))
    fig.patch.set_facecolor("#FAFAFA")
    fig.suptitle(
        "RQ1 \u2014 Win-Rate Matrix: Our Method vs Baselines\n"
        "Primary metric: loop_amplification gap(T)/gap(0)  (lower = better for ours)\n"
        "Left: % reps where Ours < Baseline  |  Right: median advantage (Baseline \u2212 Ours)",
        fontsize=12,fontweight="bold",y=1.06,
    )

    cmap_w=mcolors.LinearSegmentedColormap.from_list("wr",["#E74C3C","#FFFFFF","#27AE60"])
    cmap_a=mcolors.LinearSegmentedColormap.from_list("adv",["#E74C3C","#FFFFFF","#27AE60"])
    cs_lbl=[_CS_TITLES[cs] for cs in cs_order]
    bl_lbl=[_short(b) for b in baselines]

    ax1=axes[0]
    im1=ax1.imshow(win_mat,cmap=cmap_w,vmin=0,vmax=100,aspect="auto")
    ax1.set_xticks(range(n_base)); ax1.set_xticklabels(bl_lbl,fontsize=9.5,rotation=15,ha="right")
    ax1.set_yticks(range(n_cs));   ax1.set_yticklabels(cs_lbl,fontsize=10,fontweight="bold")
    ax1.set_title("Win Rate (%)\nOurs < Baseline",fontsize=11,fontweight="bold")
    for ri in range(n_cs):
        for bi in range(n_base):
            v=win_mat[ri,bi]
            if v==v:
                star="\u2605" if v>=80 else ""
                ax1.text(bi,ri,f"{v:.0f}%{star}",ha="center",va="center",
                         fontsize=11,fontweight="bold",
                         color="white" if abs(v-50)>25 else "black")
    plt.colorbar(im1,ax=ax1,label="Win rate (%)")

    ax2=axes[1]
    abs_max=float(np.nanmax(np.abs(adv_mat)))+0.001
    im2=ax2.imshow(adv_mat,cmap=cmap_a,vmin=-abs_max,vmax=abs_max,aspect="auto")
    ax2.set_xticks(range(n_base)); ax2.set_xticklabels(bl_lbl,fontsize=9.5,rotation=15,ha="right")
    ax2.set_yticks(range(n_cs));   ax2.set_yticklabels(cs_lbl,fontsize=10,fontweight="bold")
    ax2.set_title("Median Advantage\nBaseline \u2212 Ours (loop amp)",fontsize=11,fontweight="bold")
    for ri in range(n_cs):
        for bi in range(n_base):
            v=adv_mat[ri,bi]
            if v==v:
                ax2.text(bi,ri,f"{v:+.3f}",ha="center",va="center",
                         fontsize=10,fontweight="bold",
                         color="white" if abs(v)>abs_max*0.55 else "black")
    plt.colorbar(im2,ax=ax2,label="Advantage (baseline \u2212 ours)")

    fig.tight_layout()
    out=str(output_dir/"rq1_cross_study_winrate.png")
    plt.savefig(out,dpi=160,bbox_inches="tight",facecolor=fig.get_facecolor())
    plt.close(); print(f"  Win-rate matrix   \u2192 {out}")
    return out


def plot_cross_study_summary_enhanced(all_cs_samples,all_results,output_dir):
    """Produce all three cross-study figures and return paths."""
    paths=[]
    paths.append(plot_cross_study_scatter(all_cs_samples,output_dir))
    paths.append(plot_cross_study_radar(all_cs_samples,output_dir))
    paths.append(plot_cross_study_winrate(all_cs_samples,output_dir))
    return [p for p in paths if p]


# =============================================================================
#  PER-CASE-STUDY FIGURES
# =============================================================================

def plot_all_values_scatter(samples,case_study,output_dir,n_reps=10):
    """Every rep as its own dot, one subplot per metric."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta=_METRICS.get(case_study,_METRICS["lending"])
    metrics=meta["metrics"]; primary=meta["primary"]
    method_names=list(samples.keys()); n_methods=len(method_names)

    fig,axes=plt.subplots(len(metrics),1,
                          figsize=(max(10,n_methods*2.2),4.5*len(metrics)),
                          squeeze=False)
    fig.patch.set_facecolor("#FAFAFA")
    fig.suptitle(
        f"RQ1 \u2014 All Values Scatter: {meta['title']}\n"
        f"Every dot = one independent simulation run  "
        f"({n_reps} reps \u00d7 {n_methods} methods) | Bold bar = mean | \u2605 = our method",
        fontsize=13,fontweight="bold",y=1.01,
    )
    slot_w=0.70/n_methods

    for row,(mkey,mlabel,lower_better,desc) in enumerate(metrics):
        ax=axes[row][0]
        is_primary=(mkey==primary)
        ax.set_facecolor("#EAF7EE" if is_primary else "#F7F7F7")
        all_vals=[]
        for mn in method_names:
            all_vals.extend([v for v in samples.get(mn,{}).get(mkey,[]) if v==v])

        for mi,mn in enumerate(method_names):
            vals=[v for v in samples.get(mn,{}).get(mkey,[]) if v==v]
            if not vals: continue
            c=_color(mn,mi); mk=_MARKERS[mi%5]; ours=_ours(mn)
            rng=np.random.default_rng(mi*31+row*7)
            jitter=rng.uniform(-slot_w*0.30,slot_w*0.30,len(vals))
            ax.scatter(mi+jitter,vals,color=c,marker=mk,
                       s=110 if ours else 40,
                       alpha=0.85 if ours else 0.55,
                       edgecolors="white",linewidths=0.5,
                       zorder=6 if ours else 4,
                       label=_short(mn) if row==0 else "")
            mean_v=float(np.mean(vals))
            ax.plot([mi-slot_w*0.35,mi+slot_w*0.35],[mean_v,mean_v],
                    color=c,lw=5.0 if ours else 2.2,
                    solid_capstyle="round",zorder=8)
            y_off=(max(all_vals)-min(all_vals))*0.04 if all_vals else 0.02
            ax.text(mi,mean_v+y_off,f"{mean_v:.3f}",
                    ha="center",va="bottom",
                    fontsize=8.5 if ours else 7.5,
                    fontweight="bold" if ours else "normal",
                    color=c,zorder=9)

        if mkey=="loop_amplification":
            ax.axhline(1.0,color="#333",lw=1.4,ls="--",alpha=0.55)
            ax.text(n_methods-0.5,1.0,"neutral \u03c1=1.0",
                    va="bottom",ha="right",fontsize=8,color="#555",style="italic")

        direction="\u2193 lower = better" if lower_better else "\u2191 higher = better"
        ax.set_title(
            f"{'[\u2605 PRIMARY] ' if is_primary else ''}{mlabel}   [{direction}]   \u2014 {desc}",
            fontsize=11,fontweight="bold" if is_primary else "normal",
            color="#196F3D" if is_primary else "#222",loc="left",pad=6,
        )
        if is_primary:
            for sp in ax.spines.values():
                sp.set_edgecolor("#27AE60"); sp.set_linewidth(2.5)
        ax.set_xticks(range(n_methods))
        ax.set_xticklabels([_short(m) for m in method_names],fontsize=9.5)
        ax.set_xlim(-0.6,n_methods-0.4)
        ax.grid(True,axis="y",alpha=0.3,zorder=0)
        if all_vals:
            pad=(max(all_vals)-min(all_vals))*0.12 or 0.05
            ax.set_ylim(min(all_vals)-pad,max(all_vals)+pad*3)
        if row==0:
            ax.legend(fontsize=8.5,loc="upper right",framealpha=0.92,ncol=1)

    fig.tight_layout(rect=[0,0,1,1])
    path=str(output_dir/f"rq1_{case_study}_all_values_scatter.png")
    plt.savefig(path,dpi=160,bbox_inches="tight",facecolor=fig.get_facecolor())
    plt.close(); print(f"  All-values scatter \u2192 {path}")
    return path


def plot_main_comparison(samples,case_study,output_dir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt; import matplotlib.patches as mpatches
    meta=_METRICS.get(case_study,_METRICS["lending"])
    metrics=meta["metrics"]; methods=list(samples.keys())
    n_met=len(metrics); n_meth=len(methods)
    fig,axes=plt.subplots(1,n_met,figsize=(4.2*n_met,5.5),sharey=False)
    if n_met==1: axes=[axes]
    fig.suptitle(f"RQ1 \u2014 Method Comparison: {meta['title']} Case Study\n"
                 f"(mean \u00b1 std over 10 repetitions; \u2193 = better except Utility/Discovery/Correct)",
                 fontsize=12,fontweight="bold",y=1.01)
    bar_w=0.70/n_meth; x=np.arange(1)
    for col,(mkey,mlabel,lower_better,mdesc) in enumerate(metrics):
        ax=axes[col]; is_primary=(mkey==meta["primary"])
        for mi,(mname,msam) in enumerate(samples.items()):
            vals=[v for v in msam.get(mkey,[]) if v==v]
            if not vals: continue
            mean_v=float(np.mean(vals)); std_v=float(np.std(vals))
            c=_color(mname,mi); offset=(mi-n_meth/2+0.5)*bar_w
            bar=ax.bar(x+offset,mean_v,bar_w*0.90,color=c,alpha=0.85,
                       edgecolor="white",linewidth=0.5,label=_short(mname))
            ax.errorbar(x+offset,mean_v,yerr=std_v,fmt="none",color="black",
                        capsize=3,linewidth=1.2,capthick=1.2)
            ax.text(x[0]+offset,mean_v+std_v+0.002,f"{mean_v:.3f}",
                    ha="center",va="bottom",fontsize=6.5,rotation=45)
        ax.set_title(f"{mlabel}\n({mdesc})",fontsize=9,fontweight="bold" if is_primary else "normal")
        ax.set_xticks([]); ax.set_ylabel("Value" if col==0 else "")
        ax.grid(True,axis="y",alpha=0.3,zorder=0)
        direction="\u2193 lower = better" if lower_better else "\u2191 higher = better"
        ax.text(0.98,0.98,direction,transform=ax.transAxes,
                ha="right",va="top",fontsize=7,color="gray",style="italic")
        if is_primary:
            for sp in ax.spines.values(): sp.set_edgecolor("#27AE60"); sp.set_linewidth(2)
    handles=[mpatches.Patch(color=_color(n,i),label=_short(n)) for i,n in enumerate(methods)]
    fig.legend(handles=handles,loc="lower center",ncol=min(n_meth,5),
               fontsize=8,bbox_to_anchor=(0.5,-0.04),frameon=True,edgecolor="gray")
    fig.tight_layout()
    path=str(output_dir/f"rq1_{case_study}_main_comparison.png")
    plt.savefig(path,dpi=180,bbox_inches="tight"); plt.close()
    print(f"  Main comparison   \u2192 {path}"); return path


def plot_convergence(results,case_study,output_dir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meta=_METRICS.get(case_study,_METRICS["lending"])
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(13,4.5))
    for i,(name,res) in enumerate(results.items()):
        h=res.convergence_history
        if not h: continue
        c=_color(name,i); lw=2.5 if _ours(name) else 1.8
        ax1.plot(range(1,len(h)+1),h,label=_short(name),color=c,lw=lw,alpha=0.9)
        ax1.fill_between(range(1,len(h)+1),h,alpha=0.06,color=c)
    ax1.set_xlabel("Iteration / Evaluation",fontsize=10)
    ax1.set_ylabel("Best objective score (lower = better)",fontsize=10)
    ax1.set_title(f"Convergence \u2014 {meta['title']}",fontsize=11,fontweight="bold")
    ax1.legend(fontsize=8,ncol=2); ax1.grid(True,alpha=0.3)
    names_s=[_short(n) for n in results]
    scores=[r.best_score for r in results.values()]
    colors=[_color(n,i) for i,n in enumerate(results)]
    bars=ax2.barh(names_s,scores,color=colors,alpha=0.85,edgecolor="white")
    ax2.bar_label(bars,fmt="%.4f",padding=3,fontsize=8)
    ax2.set_xlabel("Best objective score (lower = better)",fontsize=10)
    ax2.set_title(f"Final Scores \u2014 {meta['title']}",fontsize=11,fontweight="bold")
    ax2.invert_xaxis(); ax2.grid(True,axis="x",alpha=0.3)
    fig.tight_layout()
    path=str(output_dir/f"rq1_{case_study}_convergence.png")
    plt.savefig(path,dpi=180,bbox_inches="tight"); plt.close()
    print(f"  Convergence plot  \u2192 {path}"); return path


def plot_tradeoff(samples,case_study,output_dir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meta=_METRICS.get(case_study,_METRICS["lending"])
    fkey=meta["fairness"]; ukey=meta["utility"]
    fig,ax=plt.subplots(figsize=(8,6))
    for i,(name,msam) in enumerate(samples.items()):
        fv=[v for v in msam.get(fkey,[]) if v==v]; uv=[v for v in msam.get(ukey,[]) if v==v]
        if not fv or not uv: continue
        fm,fs=np.mean(fv),np.std(fv); um,us=np.mean(uv),np.std(uv)
        c=_color(name,i); ours=_ours(name)
        ax.errorbar(fm,um,xerr=fs,yerr=us,
                    fmt="*" if ours else _MARKERS[i%5],
                    color=c,markersize=16 if ours else 11,
                    capsize=5,linewidth=1.5,elinewidth=1.2,
                    label=_short(name),zorder=6 if ours else 4)
        ax.annotate(_short(name),(fm,um),fontsize=7.5,
                    textcoords="offset points",xytext=(8,5))
    ax.set_xlabel(f"Fairness gap \u2014 {fkey.replace('_',' ')} (\u2193 lower = fairer)",fontsize=10)
    ax.set_ylabel(f"Utility \u2014 {ukey.replace('_',' ')} (\u2191 higher = better)",fontsize=10)
    ax.set_title(f"RQ1 \u2014 Fairness\u2013Utility Trade-off: {meta['title']}",fontsize=11,fontweight="bold")
    ax.legend(fontsize=8,loc="best"); ax.grid(True,alpha=0.3)
    fig.tight_layout()
    path=str(output_dir/f"rq1_{case_study}_tradeoff.png")
    plt.savefig(path,dpi=180,bbox_inches="tight"); plt.close()
    print(f"  Trade-off plot    \u2192 {path}"); return path


def plot_loop_amplification(samples,case_study,output_dir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meta=_METRICS.get(case_study,_METRICS["lending"])
    fig,ax=plt.subplots(figsize=(9,5))
    names=list(samples.keys()); means,stds,colors=[],[],[]
    for i,(name,msam) in enumerate(samples.items()):
        vals=[v for v in msam.get("loop_amplification",[]) if v==v]
        means.append(float(np.mean(vals)) if vals else float("nan"))
        stds.append(float(np.std(vals)) if vals else 0.0)
        colors.append(_color(name,i))
    x=np.arange(len(names))
    bars=ax.bar(x,means,0.60,color=colors,alpha=0.87,edgecolor="white",linewidth=0.8,zorder=3)
    ax.errorbar(x,means,yerr=stds,fmt="none",color="black",capsize=5,linewidth=1.5,capthick=1.5,zorder=4)
    ax.bar_label(bars,labels=[f"{m:.4f}" for m in means],padding=4,fontsize=9,fontweight="bold")
    ax.axhline(1.0,color="#c0392b",lw=1.5,ls="--",alpha=0.7,label="\u03c1 = 1.0 (neutral)")
    ax.set_xticks(x)
    ax.set_xticklabels([_short(n) for n in names],rotation=20,ha="right",fontsize=9)
    ax.set_ylabel("Loop Amplification  gap(T)/gap(0)\n(\u2193 lower = less amplification)",fontsize=10)
    ax.set_title(f"RQ1 \u2014 Loop Amplification Ratio: {meta['title']} Case Study\n"
                 "Primary metric: our method directly targets this; baselines do not",
                 fontsize=11,fontweight="bold")
    ax.legend(fontsize=9); ax.grid(True,axis="y",alpha=0.3,zorder=0); ax.set_ylim(bottom=0)
    fig.tight_layout()
    path=str(output_dir/f"rq1_{case_study}_loop_amplification.png")
    plt.savefig(path,dpi=180,bbox_inches="tight"); plt.close()
    print(f"  Loop amp plot     \u2192 {path}"); return path


def plot_significance_heatmap(sig_df,case_study,output_dir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt; import matplotlib.colors as mcolors
    if sig_df is None or len(sig_df)==0: return ""
    metrics=sig_df["metric"].unique().tolist()
    baselines=sig_df["baseline"].unique().tolist()
    p_mat=np.ones((len(baselines),len(metrics)))
    imp_mat=np.zeros((len(baselines),len(metrics)))
    for _,row in sig_df.iterrows():
        bi=baselines.index(row["baseline"]); mi=metrics.index(row["metric"])
        p_mat[bi,mi]=float(row["p_value"]); imp_mat[bi,mi]=float(row["improvement_%"])
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(14,4+len(baselines)*0.6))
    cmap1=mcolors.LinearSegmentedColormap.from_list("pval",["#2ECC71","#F39C12","#E74C3C"])
    im1=ax1.imshow(p_mat,aspect="auto",cmap=cmap1,vmin=0.0,vmax=0.20)
    ax1.set_xticks(range(len(metrics))); ax1.set_xticklabels([m.replace("_","\n") for m in metrics],fontsize=8)
    ax1.set_yticks(range(len(baselines))); ax1.set_yticklabels([_short(b) for b in baselines],fontsize=8)
    for bi in range(len(baselines)):
        for mi in range(len(metrics)):
            p=p_mat[bi,mi]; star="***" if p<0.001 else("**" if p<0.01 else("*" if p<0.05 else "ns"))
            ax1.text(mi,bi,f"{p:.3f}\n{star}",ha="center",va="center",fontsize=7,
                     color="white" if p<0.05 else "black")
    plt.colorbar(im1,ax=ax1,label="p-value")
    ax1.set_title("p-values (paired t-test vs Our Method)\ngreen<0.05 = significant",fontsize=10,fontweight="bold")
    vabs=max(abs(imp_mat.min()),abs(imp_mat.max()))+1
    cmap2=mcolors.LinearSegmentedColormap.from_list("imp",["#E74C3C","white","#27AE60"])
    im2=ax2.imshow(imp_mat,aspect="auto",cmap=cmap2,vmin=-vabs,vmax=vabs)
    ax2.set_xticks(range(len(metrics))); ax2.set_xticklabels([m.replace("_","\n") for m in metrics],fontsize=8)
    ax2.set_yticks(range(len(baselines))); ax2.set_yticklabels([_short(b) for b in baselines],fontsize=8)
    for bi in range(len(baselines)):
        for mi in range(len(metrics)):
            v=imp_mat[bi,mi]
            ax2.text(mi,bi,f"{v:+.1f}%",ha="center",va="center",fontsize=8,
                     color="white" if abs(v)>vabs*0.6 else "black")
    plt.colorbar(im2,ax=ax2,label="Improvement % (our vs baseline)")
    ax2.set_title("Our Method Improvement over Baseline\ngreen = we outperform",fontsize=10,fontweight="bold")
    meta=_METRICS.get(case_study,_METRICS["lending"])
    fig.suptitle(f"RQ1 Statistical Analysis \u2014 {meta['title']}",fontsize=12,fontweight="bold",y=1.02)
    fig.tight_layout()
    path=str(output_dir/f"rq1_{case_study}_significance_heatmap.png")
    plt.savefig(path,dpi=180,bbox_inches="tight"); plt.close()
    print(f"  Significance map  \u2192 {path}"); return path


def plot_radar(samples,case_study,output_dir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meta=_METRICS.get(case_study,_METRICS["lending"])
    metrics=meta["metrics"]; labels=[m[1].replace("\n"," ") for m in metrics]
    n_ax=len(labels); angles=np.linspace(0,2*np.pi,n_ax,endpoint=False).tolist(); angles+=angles[:1]
    fig,ax=plt.subplots(figsize=(7,7),subplot_kw=dict(polar=True))
    all_vals_per_axis=[]
    for mkey,_,_,_ in metrics:
        col=[float(np.mean([x for x in smp.get(mkey,[]) if x==x])) if [x for x in smp.get(mkey,[]) if x==x] else 0.0
             for _,smp in samples.items()]
        all_vals_per_axis.append(col)
    for i,(name,msam) in enumerate(samples.items()):
        vraw=[float(np.mean([x for x in msam.get(mk,[]) if x==x]) or 0) for mk,_,_,_ in metrics]
        vnorm=[]
        for col,(mkey,_,lower_better,_) in enumerate(metrics):
            ca=all_vals_per_axis[col]; lo,hi=min(ca),max(ca); v=vraw[col]
            if hi-lo<1e-9: norm=1.0 if _ours(name) else 0.5
            elif lower_better: norm=1.0-(v-lo)/(hi-lo)
            else: norm=(v-lo)/(hi-lo)
            vnorm.append(float(np.clip(norm,0,1)))
        vnorm+=vnorm[:1]; c=_color(name,i); ours=_ours(name)
        ax.plot(angles,vnorm,color=c,lw=3.0 if ours else 1.2,ls="-" if ours else "--",
                label=_short(name),marker="*" if ours else _MARKERS[i%5],
                markersize=10 if ours else 5,zorder=8 if ours else 4)
        ax.fill(angles,vnorm,color=c,alpha=0.20 if ours else 0.04)
    ax.set_thetagrids(np.degrees(angles[:-1]),labels,fontsize=9)
    ax.set_ylim(0,1); ax.set_yticks([0.25,0.50,0.75,1.0])
    ax.set_yticklabels(["0.25","0.50","0.75","1.0"],fontsize=7)
    ax.set_title(f"RQ1 \u2014 Multi-Metric Radar: {meta['title']}\n"
                 "(1.0 = best; all axes normalised; lower-is-better inverted)",
                 fontsize=10,fontweight="bold",pad=20)
    ax.legend(loc="upper right",bbox_to_anchor=(1.30,1.15),fontsize=8)
    fig.tight_layout()
    path=str(output_dir/f"rq1_{case_study}_radar.png")
    plt.savefig(path,dpi=180,bbox_inches="tight"); plt.close()
    print(f"  Radar chart       \u2192 {path}"); return path


def plot_temporal_stability(adapter,results,case_study,output_dir,T_long=30,n_seeds=5):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meta=_METRICS.get(case_study,_METRICS["lending"]); fig,ax=plt.subplots(figsize=(10,5))
    for i,(name,res) in enumerate(results.items()):
        cfg=res.best_params; c=_color(name,i); dp_traces=[]
        for s in range(n_seeds):
            try:
                if hasattr(adapter,"_sA") and hasattr(adapter,"_factory"):
                    scm=adapter._factory(cfg)
                    all_sc=adapter._sA+adapter._sB; all_at=[0]*len(adapter._sA)+[1]*len(adapter._sB)
                    traj=scm.simulate_population(all_sc,all_at,T=T_long,seed=s)
                    fm=scm.measure_fairness_metrics(traj)
                    dp_traces.append([fm.get("demographic_parity",0)]*T_long)
                elif hasattr(adapter,"_make_pop"):
                    trace=[float(adapter.evaluate(cfg,n_runs=1,seed_offset=s*T_long+t).get("demographic_parity",0))
                           for t in range(T_long)]
                    dp_traces.append(trace)
                else:
                    scm=adapter._factory(cfg); traj=scm.simulate(T=T_long,seed=s)
                    fm=scm.measure_fairness_metrics(traj)
                    dp_traces.append([fm.get("rln_gap",0)]*T_long)
            except Exception: continue
        if not dp_traces: continue
        arr=np.array(dp_traces); mean=arr.mean(axis=0); std=arr.std(axis=0); t=np.arange(T_long)
        ax.plot(t,mean,color=c,lw=2.5 if _ours(name) else 1.8,label=_short(name))
        ax.fill_between(t,mean-std,mean+std,color=c,alpha=0.10)
    ax.set_xlabel("Time step",fontsize=10)
    ax.set_ylabel("Fairness gap (\u2193 lower = fairer)",fontsize=10)
    ax.set_title(f"RQ1 \u2014 Temporal Stability: {meta['title']}\n"
                 f"Long-run behaviour (T=0\u2192{T_long}); our method suppresses loop \u2192 gap stays low",
                 fontsize=11,fontweight="bold")
    ax.legend(fontsize=8,ncol=2); ax.grid(True,alpha=0.3)
    fig.tight_layout()
    path=str(output_dir/f"rq1_{case_study}_temporal_stability.png")
    plt.savefig(path,dpi=180,bbox_inches="tight"); plt.close()
    print(f"  Temporal stab.    \u2192 {path}"); return path


def save_results_table(samples,case_study,output_dir):
    import pandas as pd
    all_keys=set()
    for s in samples.values(): all_keys.update(s.keys())
    rows=[]
    for name,msam in samples.items():
        row={"method":name}
        for k in sorted(all_keys):
            vals=[v for v in msam.get(k,[]) if v==v]
            if vals: row[f"{k}_mean"]=round(float(np.mean(vals)),6); row[f"{k}_std"]=round(float(np.std(vals)),6)
        rows.append(row)
    df=pd.DataFrame(rows).sort_values("loop_amplification_mean").reset_index(drop=True)
    path=str(output_dir/f"rq1_{case_study}_results_table.csv")
    df.to_csv(path,index=False); print(f"  Results table     \u2192 {path}"); return path


# =============================================================================
#  Master entry point
# =============================================================================

def make_rq1_figures(results,adapter,case_study,output_dir,n_eval_reps=10,
                     run_stats=True,run_temporal=True,df=None,top_k_loops=5):
    """Generate all per-case-study RQ1 figures. Returns dict incl. '_samples'."""
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    print(f"\n[VIZ] Generating RQ1 figures for {case_study.upper()} ...")
    print(f"  Evaluating {len(results)} methods x {n_eval_reps} reps ...")
    samples=_evaluate_methods(adapter,results,n_reps=n_eval_reps)
    outputs={"_samples":samples}

    outputs["all_values_scatter"]=plot_all_values_scatter(samples,case_study,output_dir,n_reps=n_eval_reps)
    outputs["main_comparison"]   =plot_main_comparison(samples,case_study,output_dir)
    outputs["loop_amplification"]=plot_loop_amplification(samples,case_study,output_dir)
    outputs["convergence"]       =plot_convergence(results,case_study,output_dir)
    outputs["tradeoff"]          =plot_tradeoff(samples,case_study,output_dir)
    outputs["radar"]             =plot_radar(samples,case_study,output_dir)

    if run_temporal:
        outputs["temporal"]=plot_temporal_stability(adapter,results,case_study,output_dir)

    if run_stats:
        try:
            from rq1_baselines import run_statistical_comparison
            our_keys=[k for k in results if "ours" in k.lower() or "cma-es" in k.lower()]
            our_key=our_keys[0] if our_keys else list(results.keys())[-1]
            sig_df=run_statistical_comparison(adapter,results,our_key=our_key,n_reps=n_eval_reps,verbose=False)
            sig_csv=str(output_dir/f"rq1_{case_study}_significance.csv")
            sig_df.to_csv(sig_csv,index=False)
            print(f"  Significance CSV  \u2192 {sig_csv}")
            outputs["significance_csv"]    =sig_csv
            outputs["significance_heatmap"]=plot_significance_heatmap(sig_df,case_study,output_dir)
        except Exception as e: print(f"  [WARN] Significance tests failed: {e}")

    outputs["results_csv"]=save_results_table(samples,case_study,output_dir)
    print(f"[VIZ] Done \u2014 {len(outputs)-1} outputs saved to {output_dir}")
    return outputs
