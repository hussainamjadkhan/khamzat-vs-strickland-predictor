import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib.gridspec import GridSpec
import os


# ── Style Configuration ─────────────────────────────────────────
COLORS = {
    "bg": "#0d1117",
    "card": "#161b22",
    "text": "#e6edf3",
    "text_secondary": "#8b949e",
    "red": "#ff4444",
    "red_light": "#ff6b6b",
    "blue": "#58a6ff",
    "blue_light": "#79c0ff",
    "green": "#3fb950",
    "gold": "#f0c14b",
    "purple": "#bc8cff",
    "orange": "#f0883e",
    "grid": "#21262d",
    "border": "#30363d",
}


def setup_style():
    """Apply dark theme styling to all plots."""
    plt.rcParams.update({
        "figure.facecolor": COLORS["bg"],
        "axes.facecolor": COLORS["card"],
        "axes.edgecolor": COLORS["border"],
        "axes.labelcolor": COLORS["text"],
        "text.color": COLORS["text"],
        "xtick.color": COLORS["text_secondary"],
        "ytick.color": COLORS["text_secondary"],
        "grid.color": COLORS["grid"],
        "grid.alpha": 0.3,
        "font.family": "sans-serif",
        "font.size": 11,
    })


def plot_fighter_comparison_radar(red_profile: dict, blue_profile: dict,
                                  red_name: str, blue_name: str,
                                  output_path: str = "outputs/plots"):
    """
    Radar chart comparing two fighters across key stats.
    """
    setup_style()

    categories = [
        "Str. Volume", "Str. Accuracy", "Str. Defense",
        "TD Avg", "TD Accuracy", "TD Defense",
        "Sub Avg", "Damage Avoided"
    ]

    # Normalize stats to 0-1 scale
    red_vals = [
        min(red_profile.get("splm", 0) / 8, 1),
        red_profile.get("str_acc", 0) / 100,
        red_profile.get("str_def", 0) / 100,
        min(red_profile.get("td_avg", 0) / 6, 1),
        red_profile.get("td_avg_acc", 0) / 100,
        red_profile.get("td_def", 0) / 100,
        min(red_profile.get("sub_avg", 0) / 3, 1),
        max(0, 1 - red_profile.get("sapm", 0) / 8),
    ]
    blue_vals = [
        min(blue_profile.get("splm", 0) / 8, 1),
        blue_profile.get("str_acc", 0) / 100,
        blue_profile.get("str_def", 0) / 100,
        min(blue_profile.get("td_avg", 0) / 6, 1),
        blue_profile.get("td_avg_acc", 0) / 100,
        blue_profile.get("td_def", 0) / 100,
        min(blue_profile.get("sub_avg", 0) / 3, 1),
        max(0, 1 - blue_profile.get("sapm", 0) / 8),
    ]

    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    red_vals += red_vals[:1]
    blue_vals += blue_vals[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    # Draw radar
    ax.plot(angles, red_vals, "o-", linewidth=2.5, color=COLORS["red"],
            label=red_name, markersize=8)
    ax.fill(angles, red_vals, alpha=0.15, color=COLORS["red"])

    ax.plot(angles, blue_vals, "o-", linewidth=2.5, color=COLORS["blue"],
            label=blue_name, markersize=8)
    ax.fill(angles, blue_vals, alpha=0.15, color=COLORS["blue"])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=12, color=COLORS["text"])
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], size=9,
                        color=COLORS["text_secondary"])
    ax.spines["polar"].set_color(COLORS["border"])
    ax.grid(color=COLORS["grid"], alpha=0.3)

    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1),
              fontsize=13, framealpha=0.8,
              facecolor=COLORS["card"], edgecolor=COLORS["border"])

    plt.title(f"{red_name} vs {blue_name}\nFighter Comparison",
              size=18, fontweight="bold", color=COLORS["text"], pad=30)

    os.makedirs(output_path, exist_ok=True)
    path = f"{output_path}/fighter_radar.png"
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=COLORS["bg"], edgecolor="none")
    plt.close()
    print(f"   Saved: {path}")
    return path


def plot_model_comparison(results: dict, output_path: str = "outputs/plots"):
    """Bar chart comparing model performance metrics."""
    setup_style()

    models = list(results.keys())
    metrics = ["accuracy", "f1", "roc_auc", "precision", "recall"]
    metric_labels = ["Accuracy", "F1 Score", "ROC AUC", "Precision", "Recall"]

    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(models))
    width = 0.15
    colors = [COLORS["red"], COLORS["blue"], COLORS["green"],
              COLORS["gold"], COLORS["purple"]]

    for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
        values = [results[m][metric] for m in models]
        bars = ax.bar(x + i * width, values, width, label=label,
                      color=colors[i], alpha=0.85, edgecolor="none")
        # Value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom",
                    fontsize=8, color=COLORS["text_secondary"])

    ax.set_xlabel("Model", fontsize=13)
    ax.set_ylabel("Score", fontsize=13)
    ax.set_title("Model Performance Comparison", fontsize=16, fontweight="bold", pad=15)
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.8,
              facecolor=COLORS["card"], edgecolor=COLORS["border"])
    ax.grid(axis="y", alpha=0.3)

    os.makedirs(output_path, exist_ok=True)
    path = f"{output_path}/model_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=COLORS["bg"], edgecolor="none")
    plt.close()
    print(f"   Saved: {path}")
    return path


def plot_prediction_card(red_name: str, blue_name: str,
                          red_prob: float, blue_prob: float,
                          red_profile: dict, blue_profile: dict,
                          model_name: str = "Ensemble",
                          output_path: str = "outputs/plots"):
    """
    Create a sleek prediction card for LinkedIn.
    """
    setup_style()

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")

    # Background gradient effect
    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    ax.imshow(gradient, aspect="auto", cmap="RdBu_r", alpha=0.08,
              extent=[0, 12, 0, 8])

    # Title
    ax.text(6, 7.4, "UFC MIDDLEWEIGHT CHAMPIONSHIP", ha="center",
            fontsize=11, color=COLORS["gold"], fontweight="bold",
            style="italic", alpha=0.8)
    ax.text(6, 6.8, "ML FIGHT PREDICTION", ha="center",
            fontsize=22, color=COLORS["text"], fontweight="bold")

    # VS
    ax.text(6, 5.2, "VS", ha="center", fontsize=28,
            color=COLORS["text_secondary"], fontweight="bold", alpha=0.5)

    # Red corner (left)
    ax.text(2.5, 5.8, red_name.upper(), ha="center", fontsize=18,
            color=COLORS["red_light"], fontweight="bold")
    ax.text(2.5, 5.2, f"{int(red_profile.get('wins', 0))}-{int(red_profile.get('losses', 0))}",
            ha="center", fontsize=14, color=COLORS["text_secondary"])

    # Probability bar - Red
    bar_width = 3.5 * red_prob
    rect_r = mpatches.FancyBboxPatch((0.7, 4.2), bar_width, 0.5,
                                       boxstyle="round,pad=0.05",
                                       facecolor=COLORS["red"], alpha=0.8)
    ax.add_patch(rect_r)
    ax.text(2.5, 4.45, f"{red_prob:.1%}", ha="center",
            fontsize=16, color="white", fontweight="bold")

    # Blue corner (right)
    ax.text(9.5, 5.8, blue_name.upper(), ha="center", fontsize=18,
            color=COLORS["blue_light"], fontweight="bold")
    ax.text(9.5, 5.2, f"{int(blue_profile.get('wins', 0))}-{int(blue_profile.get('losses', 0))}",
            ha="center", fontsize=14, color=COLORS["text_secondary"])

    # Probability bar - Blue
    bar_width_b = 3.5 * blue_prob
    rect_b = mpatches.FancyBboxPatch((11.3 - bar_width_b, 4.2), bar_width_b, 0.5,
                                       boxstyle="round,pad=0.05",
                                       facecolor=COLORS["blue"], alpha=0.8)
    ax.add_patch(rect_b)
    ax.text(9.5, 4.45, f"{blue_prob:.1%}", ha="center",
            fontsize=16, color="white", fontweight="bold")

    # Winner declaration
    winner = red_name if red_prob > blue_prob else blue_name
    winner_color = COLORS["red_light"] if red_prob > blue_prob else COLORS["blue_light"]
    conf = max(red_prob, blue_prob)
    conf_label = "HIGH" if conf > 0.7 else "MEDIUM" if conf > 0.6 else "LOW"

    ax.text(6, 3.2, f"PREDICTED WINNER", ha="center",
            fontsize=11, color=COLORS["text_secondary"])
    ax.text(6, 2.5, winner.upper(), ha="center",
            fontsize=24, color=winner_color, fontweight="bold")
    ax.text(6, 1.8, f"{conf_label} CONFIDENCE ({conf:.1%})", ha="center",
            fontsize=12, color=COLORS["gold"])

    # Key stats
    stats_text = (
        f"SLpM: {red_profile.get('splm',0):.1f} vs {blue_profile.get('splm',0):.1f}  |  "
        f"TD Avg: {red_profile.get('td_avg',0):.1f} vs {blue_profile.get('td_avg',0):.1f}  |  "
        f"Str Def: {red_profile.get('str_def',0)}% vs {blue_profile.get('str_def',0)}%"
    )
    ax.text(6, 0.8, stats_text, ha="center", fontsize=9,
            color=COLORS["text_secondary"], alpha=0.7)

    ax.text(6, 0.3, f"Model: {model_name} | Trained on 8,000+ UFC fights",
            ha="center", fontsize=8, color=COLORS["text_secondary"], alpha=0.5)

    # Border
    border = mpatches.FancyBboxPatch((0.1, 0.1), 11.8, 7.6,
                                       boxstyle="round,pad=0.1",
                                       fill=False, edgecolor=COLORS["border"],
                                       linewidth=2)
    ax.add_patch(border)

    os.makedirs(output_path, exist_ok=True)
    path = f"{output_path}/prediction_card.png"
    plt.savefig(path, dpi=200, bbox_inches="tight",
                facecolor=COLORS["bg"], edgecolor="none")
    plt.close()
    print(f"   Saved: {path}")
    return path


def plot_feature_importance(model, feature_cols, top_n=15,
                            output_path="outputs/plots"):
    """Plot feature importance from the best model."""
    setup_style()

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        # LogisticRegression — use absolute coefficient values
        importances = np.abs(model.coef_[0])
    else:
        print("   Model doesn't support feature importance extraction")
        return None

    feat_imp = pd.DataFrame({
        "feature": feature_cols,
        "importance": importances
    }).sort_values("importance", ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(12, 8))

    colors = [COLORS["blue"] if imp < feat_imp["importance"].median()
              else COLORS["gold"] for imp in feat_imp["importance"]]

    ax.barh(range(len(feat_imp)), feat_imp["importance"],
            color=colors, alpha=0.85, edgecolor="none", height=0.7)

    ax.set_yticks(range(len(feat_imp)))
    ax.set_yticklabels(feat_imp["feature"].str.replace("_diff", " Δ").str.replace("rolling_", "Recent ").str.replace("_", " ").str.title(),
                       fontsize=10)
    ax.set_xlabel("Feature Importance", fontsize=13)
    ax.set_title(f"Top {top_n} Most Important Features", fontsize=16,
                 fontweight="bold", pad=15)
    ax.grid(axis="x", alpha=0.3)

    os.makedirs(output_path, exist_ok=True)
    path = f"{output_path}/feature_importance.png"
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=COLORS["bg"], edgecolor="none")
    plt.close()
    print(f"   Saved: {path}")
    return path


def plot_weight_cut_impact(red_name, blue_name, raw_red, raw_blue,
                            adj_red, adj_blue, output_path="outputs/plots"):
    """
    Side-by-side horizontal bars: raw model prediction vs adjusted (after weight cut).
    """
    setup_style()

    fig, ax = plt.subplots(figsize=(12, 6))

    r_short = red_name.split()[-1]
    b_short = blue_name.split()[-1]

    categories = [f"{b_short}\n(Adjusted)", f"{r_short}\n(Adjusted)",
                  f"{b_short}\n(Raw Model)", f"{r_short}\n(Raw Model)"]
    values = [adj_blue, adj_red, raw_blue, raw_red]
    colors = [COLORS["blue"], COLORS["red"], COLORS["blue"], COLORS["red"]]
    alphas = [0.9, 0.9, 0.35, 0.35]

    bars = ax.barh(categories, values, color=colors, edgecolor="none", height=0.6)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)

    for bar, val in zip(bars, values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.1%}", va="center", fontsize=14, fontweight="bold",
                color=COLORS["text"])

    # Shift annotation
    shift = adj_red - raw_red
    ax.text(0.98, 0.05,
            f"Weight Cut Shift: {shift:+.1%} for {r_short}",
            transform=ax.transAxes, ha="right", fontsize=11,
            color=COLORS["orange"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=COLORS["card"],
                      edgecolor=COLORS["orange"], alpha=0.8))

    ax.set_xlim(0, 1)
    ax.set_xlabel("Win Probability", fontsize=13)
    ax.set_title("Weight Cut Impact on Prediction", fontsize=18,
                 fontweight="bold", pad=20)
    ax.axvline(0.5, color=COLORS["text_secondary"], linestyle="--", alpha=0.3)
    ax.grid(axis="x", alpha=0.2)

    # Divider between raw and adjusted
    ax.axhline(1.5, color=COLORS["border"], linestyle="-", alpha=0.5, linewidth=1.5)
    ax.text(0.5, 3.3, "RAW MODEL", fontsize=9, color=COLORS["text_secondary"],
            alpha=0.6, ha="center", transform=ax.get_yaxis_transform())
    ax.text(0.5, 1.1, "AFTER WEIGHT CUT ADJ.", fontsize=9, color=COLORS["orange"],
            alpha=0.8, ha="center", fontweight="bold",
            transform=ax.get_yaxis_transform())

    os.makedirs(output_path, exist_ok=True)
    path = f"{output_path}/weight_cut_impact.png"
    plt.savefig(path, dpi=200, bbox_inches="tight",
                facecolor=COLORS["bg"], edgecolor="none")
    plt.close()
    print(f"   Saved: {path}")
    return path


def plot_weight_cut_waterfall(red_name, raw_red, adj_red,
                               cut_kg=21, output_path="outputs/plots"):
    """
    Waterfall-style chart showing how the raw prediction is adjusted step by step.
    """
    setup_style()

    r_short = red_name.split()[-1]

    # Penalty breakdown (must match prediction.py logic)
    from prediction import compute_weight_cut_penalty
    cut_penalty = compute_weight_cut_penalty(cut_kg)
    below_class_penalty = 0.10

    steps =      ["Raw Model",      f"{cut_kg}kg Weight Cut", "Below Natural Class", "Final Adjusted"]
    penalties =  [0,                 cut_penalty,               below_class_penalty,   0]

    # Walk through the waterfall
    running_prob = raw_red
    probs = [running_prob]
    from prediction import apply_adjustments_to_prob
    for p in penalties[1:-1]:
        running_prob = apply_adjustments_to_prob(running_prob, p)
        probs.append(running_prob)
    probs.append(adj_red)  # final

    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(steps))
    bar_colors = [COLORS["green"], COLORS["red"], COLORS["orange"], COLORS["gold"]]

    bars = ax.bar(x, probs, color=bar_colors, alpha=0.85, edgecolor="none", width=0.55)

    # Value labels
    for bar, prob in zip(bars, probs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{prob:.1%}", ha="center", fontsize=14, fontweight="bold",
                color=COLORS["text"])

    # Drop arrows between bars
    for i in range(len(probs) - 1):
        drop = probs[i] - probs[i + 1]
        if drop > 0.001:
            mid_x = (i + i + 1) / 2
            mid_y = (probs[i] + probs[i + 1]) / 2
            ax.annotate(f"-{drop:.1%}", xy=(mid_x, mid_y), fontsize=10,
                        color=COLORS["red_light"], fontweight="bold",
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.2",
                                  facecolor=COLORS["card"], alpha=0.8,
                                  edgecolor=COLORS["red_light"]))

    ax.set_xticks(x)
    ax.set_xticklabels(steps, fontsize=11)
    ax.set_ylabel(f"{r_short} Win Probability", fontsize=13)
    ax.set_ylim(0, 1)
    ax.set_title(f"How the 21kg Weight Cut Affects {r_short}'s Chances",
                 fontsize=16, fontweight="bold", pad=15)
    ax.grid(axis="y", alpha=0.2)
    ax.axhline(0.5, color=COLORS["text_secondary"], linestyle="--", alpha=0.3)

    os.makedirs(output_path, exist_ok=True)
    path = f"{output_path}/weight_cut_waterfall.png"
    plt.savefig(path, dpi=200, bbox_inches="tight",
                facecolor=COLORS["bg"], edgecolor="none")
    plt.close()
    print(f"   Saved: {path}")
    return path


def generate_all_plots(df, models, feature_cols, results, best_model_name,
                        predictions, red_name, blue_name,
                        adj_red, adj_blue,
                        output_path="outputs/plots"):
    """Generate all visualization plots."""
    print(f"\n{'=' * 60}")
    print("GENERATING VISUALIZATIONS")
    print(f"{'=' * 60}")

    # Compute raw ensemble (before weight cut adjustment) from model predictions
    import numpy as np
    raw_red = np.mean([p["red_prob"] for p in predictions.values()])
    raw_blue = 1 - raw_red

    # Get fighter profiles
    from prediction import get_fighter_profile
    red_profile = get_fighter_profile(df, red_name)
    blue_profile = get_fighter_profile(df, blue_name)

    # 1. Fighter comparison radar
    print("\n1. Fighter Comparison Radar Chart")
    plot_fighter_comparison_radar(red_profile, blue_profile, red_name, blue_name, output_path)

    # 2. Model comparison
    print("\n2. Model Performance Comparison")
    clean_results = {k: {kk: vv for kk, vv in v.items() if kk not in ["y_pred", "y_prob"]}
                     for k, v in results.items()}
    plot_model_comparison(clean_results, output_path)

    # 3. Prediction card (uses adjusted probabilities)
    print("\n3. Prediction Card")
    plot_prediction_card(red_name, blue_name, adj_red, adj_blue,
                         red_profile, blue_profile, best_model_name, output_path)

    # 4. Feature importance
    print("\n4. Feature Importance")
    fi_model_name = best_model_name
    for pref in ["XGBoost", "LightGBM", "Random Forest"]:
        if pref in models:
            fi_model_name = pref
            break
    fi_model = models[fi_model_name]["model"]
    print(f"   Using {fi_model_name} for feature importance")
    plot_feature_importance(fi_model, feature_cols, output_path=output_path)

    # 5. Weight cut impact (raw vs adjusted)
    print("\n5. Weight Cut Impact")
    plot_weight_cut_impact(red_name, blue_name, raw_red, raw_blue,
                           adj_red, adj_blue, output_path)

    # 6. Weight cut waterfall breakdown
    print("\n6. Weight Cut Waterfall")
    plot_weight_cut_waterfall(red_name, raw_red, adj_red, output_path=output_path)

    print(f"\n[OK] All plots saved to {output_path}/")
