"""
Phase 5: Fight Prediction — Chimaev vs Strickland
UFC Fight Outcome Predictor

Constructs feature vectors for both fighters using their career stats
and recent fight history, then runs predictions through all trained models.
Includes post-prediction contextual adjustments (weight cut, layoff, etc.).
"""

import numpy as np
import pandas as pd
from feature_engineering import ROLLING_STAT_COLS, CAREER_STAT_COLS, get_feature_columns


# ─────────────────────────────────────────────────────────────
# CONTEXTUAL ADJUSTMENT SYSTEM
# ─────────────────────────────────────────────────────────────
# These factors are NOT in the training data — they're applied
# as post-prediction adjustments using log-odds shifting.
# This is transparent: we show raw AND adjusted predictions.
# ─────────────────────────────────────────────────────────────

def _prob_to_logodds(p: float) -> float:
    """Convert probability to log-odds (logit)."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _logodds_to_prob(lo: float) -> float:
    """Convert log-odds back to probability (sigmoid)."""
    return 1 / (1 + np.exp(-lo))


def compute_weight_cut_penalty(cut_kg: float) -> float:
    """
    Compute a log-odds penalty for extreme weight cuts.

    Calibration (based on UFC performance research):
      - 0-7 kg  : normal cut, no penalty
      - 7-12 kg : moderate, small penalty
      - 12-18 kg: severe, noticeable penalty
      - 18+ kg  : extreme, heavy penalty (cardio, chin, power all degrade)

    A 21kg cut returns ~0.55 log-odds penalty (~12% prob shift at 50/50).
    """
    if cut_kg <= 7:
        return 0.0
    # Sigmoid-shaped penalty curve: ramps up past 7kg, saturates ~25kg
    excess = cut_kg - 7
    penalty = 0.8 * (1 / (1 + np.exp(-0.25 * (excess - 8))))
    return round(penalty, 4)


def compute_contextual_adjustments(fighter_name: str,
                                    weight_cut_kg: float = 0,
                                    fighting_below_natural: bool = False) -> dict:
    """
    Compute all contextual adjustment factors for a fighter.
    Returns a dict of {factor_name: log_odds_penalty}.
    Positive penalty = HURTS this fighter's win probability.
    """
    adjustments = {}

    # 1. Weight cut severity
    if weight_cut_kg > 7:
        penalty = compute_weight_cut_penalty(weight_cut_kg)
        adjustments["Extreme Weight Cut"] = {
            "penalty": penalty,
            "detail": f"{weight_cut_kg:.0f}kg cut (normal range: 5-10kg)",
            "impact": "Reduced cardio, chin durability, and late-round power"
        }

    # 2. Fighting below natural weight class
    if fighting_below_natural:
        penalty = 0.10  # small additional penalty
        adjustments["Below Natural Weight Class"] = {
            "penalty": penalty,
            "detail": "Fighter is competing below their natural division",
            "impact": "Compounded drain from cutting beyond optimal range"
        }

    return adjustments


def apply_adjustments_to_prob(prob: float, total_penalty: float) -> float:
    """
    Apply a log-odds penalty to a win probability.
    penalty > 0 means the fighter is disadvantaged.
    """
    lo = _prob_to_logodds(prob)
    adjusted_lo = lo - total_penalty  # subtract = hurts this fighter
    return _logodds_to_prob(adjusted_lo)


def get_fighter_recent_stats(df: pd.DataFrame, fighter_name: str,
                              n_fights: int = 5) -> dict:
    """
    Get a fighter's last N fights stats for rolling feature computation.
    """
    # Find all fights for this fighter
    r_fights = df[df["r_name"] == fighter_name].copy()
    r_fights["prefix"] = "r_"
    b_fights = df[df["b_name"] == fighter_name].copy()
    b_fights["prefix"] = "b_"

    all_fights = pd.concat([r_fights, b_fights]).sort_values("date")
    recent = all_fights.tail(n_fights)

    if len(recent) == 0:
        return None

    stats = {}
    for _, fight in recent.iterrows():
        p = fight["prefix"]
        fight_stats = {}
        for col in ROLLING_STAT_COLS:
            fight_stats[col] = fight[f"{p}{col}"]
        # Win/loss
        if p == "r_":
            fight_stats["won"] = 1 if fight["target"] == 1 else 0
        else:
            fight_stats["won"] = 1 if fight["target"] == 0 else 0
        fight_stats["finished"] = 1 if fight["method"] in ["KO/TKO", "Submission"] and fight_stats["won"] else 0
        stats[fight.name] = fight_stats

    result = {}
    past_df = pd.DataFrame(stats).T

    # Rolling averages
    for col in ROLLING_STAT_COLS:
        result[f"rolling_{col}"] = past_df[col].mean()

    # Win streak (consecutive recent wins)
    streak = 0
    for won in reversed(past_df["won"].values):
        if won == 1:
            streak += 1
        else:
            break
    result["win_streak"] = streak
    result["finish_rate"] = past_df["finished"].mean()
    result["num_past_fights"] = len(all_fights)

    return result


def get_fighter_profile(df: pd.DataFrame, fighter_name: str) -> dict:
    """Get a fighter's career stats and physical attributes."""
    # Get from most recent fight
    r_fights = df[df["r_name"] == fighter_name]
    b_fights = df[df["b_name"] == fighter_name]

    profile = {}

    if len(r_fights) > 0:
        latest = r_fights.sort_values("date").iloc[-1]
        for col in CAREER_STAT_COLS:
            profile[col] = latest[f"r_{col}"]
        profile["height"] = latest["r_height"]
        profile["reach"] = latest["r_reach"]
        profile["age"] = latest["r_age"]
        profile["stance"] = latest["r_stance"]
        profile["wins"] = latest["r_wins"]
        profile["losses"] = latest["r_losses"]
    elif len(b_fights) > 0:
        latest = b_fights.sort_values("date").iloc[-1]
        for col in CAREER_STAT_COLS:
            profile[col] = latest[f"b_{col}"]
        profile["height"] = latest["b_height"]
        profile["reach"] = latest["b_reach"]
        profile["age"] = latest["b_age"]
        profile["stance"] = latest["b_stance"]
        profile["wins"] = latest["b_wins"]
        profile["losses"] = latest["b_losses"]

    return profile


def build_prediction_features(df: pd.DataFrame, red_name: str, blue_name: str,
                               feature_cols: list, title_fight: int = 1,
                               division: str = "middleweight") -> np.ndarray:
    """
    Construct the feature vector for a hypothetical fight between two fighters.
    """
    # Get profiles and rolling stats
    red_profile = get_fighter_profile(df, red_name)
    blue_profile = get_fighter_profile(df, blue_name)
    red_rolling = get_fighter_recent_stats(df, red_name)
    blue_rolling = get_fighter_recent_stats(df, blue_name)

    if not red_profile or not blue_profile:
        raise ValueError(f"Could not find profile for {red_name} or {blue_name}")

    # Build feature dict
    features = {}

    # Physical differentials
    features["height_diff"] = red_profile["height"] - blue_profile["height"]
    features["reach_diff"] = red_profile["reach"] - blue_profile["reach"]
    # Estimate current age (fight date = now)
    features["age_diff"] = red_profile.get("age", 30) - blue_profile.get("age", 30)

    # Career stat differentials
    for col in CAREER_STAT_COLS:
        features[f"{col}_diff"] = red_profile.get(col, 0) - blue_profile.get(col, 0)

    # Rolling stat differentials
    for col in ROLLING_STAT_COLS:
        r_val = red_rolling.get(f"rolling_{col}", 0) if red_rolling else 0
        b_val = blue_rolling.get(f"rolling_{col}", 0) if blue_rolling else 0
        features[f"rolling_{col}_diff"] = r_val - b_val

    features["win_streak_diff"] = (
        (red_rolling.get("win_streak", 0) if red_rolling else 0) -
        (blue_rolling.get("win_streak", 0) if blue_rolling else 0)
    )
    features["finish_rate_diff"] = (
        (red_rolling.get("finish_rate", 0) if red_rolling else 0) -
        (blue_rolling.get("finish_rate", 0) if blue_rolling else 0)
    )
    features["experience_diff"] = (
        (red_rolling.get("num_past_fights", 0) if red_rolling else 0) -
        (blue_rolling.get("num_past_fights", 0) if blue_rolling else 0)
    )

    # Division encoding — use average red win rate for this division
    div_fights = df[df["division_clean"] == division]
    features["division_encoded"] = div_fights["target"].mean() if len(div_fights) > 0 else 0.5

    # Title fight
    features["title_fight"] = title_fight

    # Stance matchup dummies
    r_stance = red_profile.get("stance", "Unknown")
    b_stance = blue_profile.get("stance", "Unknown")
    matchup = f"{r_stance}_vs_{b_stance}"
    for col in feature_cols:
        if col.startswith("stance_"):
            features[col] = 1 if col == f"stance_{matchup}" else 0

    # Build array in correct order
    X = np.array([[features.get(col, 0) for col in feature_cols]])

    return X, features, red_profile, blue_profile, red_rolling, blue_rolling


def predict_fight(df, models, feature_cols, red_name, blue_name,
                  title_fight=1, division="middleweight",
                  red_adjustments=None, blue_adjustments=None):
    """
    Run prediction for a fight through all models.
    Optionally applies contextual adjustments (weight cut, etc.).
    """
    red_adjustments = red_adjustments or {}
    blue_adjustments = blue_adjustments or {}

    print(f"\n{'=' * 60}")
    print(f"PHASE 5: FIGHT PREDICTION")
    print(f"{'=' * 60}")
    print(f"\n{red_name} vs {blue_name}")
    print(f"Division: {division} | Title Fight: {'Yes' if title_fight else 'No'}")

    # Build features
    X, features, red_prof, blue_prof, red_roll, blue_roll = build_prediction_features(
        df, red_name, blue_name, feature_cols, title_fight, division
    )

    # Get short names for column headers (last name)
    r_short = red_name.split()[-1]
    b_short = blue_name.split()[-1]

    print(f"\n{'-' * 60}")
    print(f"{'STAT':<30} {r_short:>12} {b_short:>12} {'EDGE':>8}")
    print(f"{'-' * 60}")

    comparison_stats = [
        ("Record", f"{int(red_prof.get('wins',0))}-{int(red_prof.get('losses',0))}",
         f"{int(blue_prof.get('wins',0))}-{int(blue_prof.get('losses',0))}", ""),
        ("Height (cm)", f"{red_prof.get('height',0):.1f}",
         f"{blue_prof.get('height',0):.1f}",
         r_short if red_prof.get('height',0) > blue_prof.get('height',0) else b_short),
        ("Reach (cm)", f"{red_prof.get('reach',0):.1f}",
         f"{blue_prof.get('reach',0):.1f}",
         r_short if red_prof.get('reach',0) > blue_prof.get('reach',0) else b_short),
        ("Strikes Landed/Min", f"{red_prof.get('splm',0):.2f}",
         f"{blue_prof.get('splm',0):.2f}",
         r_short if red_prof.get('splm',0) > blue_prof.get('splm',0) else b_short),
        ("Striking Accuracy", f"{red_prof.get('str_acc',0)}%",
         f"{blue_prof.get('str_acc',0)}%",
         r_short if red_prof.get('str_acc',0) > blue_prof.get('str_acc',0) else b_short),
        ("Strikes Absorbed/Min", f"{red_prof.get('sapm',0):.2f}",
         f"{blue_prof.get('sapm',0):.2f}",
         r_short if red_prof.get('sapm',0) < blue_prof.get('sapm',0) else b_short),
        ("Striking Defense", f"{red_prof.get('str_def',0)}%",
         f"{blue_prof.get('str_def',0)}%",
         r_short if red_prof.get('str_def',0) > blue_prof.get('str_def',0) else b_short),
        ("TD Avg/15min", f"{red_prof.get('td_avg',0):.2f}",
         f"{blue_prof.get('td_avg',0):.2f}",
         r_short if red_prof.get('td_avg',0) > blue_prof.get('td_avg',0) else b_short),
        ("TD Accuracy", f"{red_prof.get('td_avg_acc',0)}%",
         f"{blue_prof.get('td_avg_acc',0)}%",
         r_short if red_prof.get('td_avg_acc',0) > blue_prof.get('td_avg_acc',0) else b_short),
        ("TD Defense", f"{red_prof.get('td_def',0)}%",
         f"{blue_prof.get('td_def',0)}%",
         r_short if red_prof.get('td_def',0) > blue_prof.get('td_def',0) else b_short),
        ("Sub Avg/15min", f"{red_prof.get('sub_avg',0):.1f}",
         f"{blue_prof.get('sub_avg',0):.1f}",
         r_short if red_prof.get('sub_avg',0) > blue_prof.get('sub_avg',0) else b_short),
    ]

    if red_roll and blue_roll:
        comparison_stats += [
            ("Win Streak", f"{red_roll.get('win_streak',0)}",
             f"{blue_roll.get('win_streak',0)}",
             r_short if red_roll.get('win_streak',0) > blue_roll.get('win_streak',0) else b_short),
            ("Finish Rate (last 5)", f"{red_roll.get('finish_rate',0):.0%}",
             f"{blue_roll.get('finish_rate',0):.0%}",
             r_short if red_roll.get('finish_rate',0) > blue_roll.get('finish_rate',0) else b_short),
        ]

    for stat_name, r_val, b_val, edge in comparison_stats:
        edge_marker = f"<- {edge}" if edge else ""
        print(f"   {stat_name:<28} {r_val:>12} {b_val:>12} {edge_marker:>14}")

    # ── Run predictions through all models ───────────────────────
    print(f"\n{'-' * 60}")
    print(f"{'MODEL PREDICTIONS':^60}")
    print(f"{'-' * 60}")

    predictions = {}
    for name, model_dict in models.items():
        model = model_dict["model"]

        prob = model.predict_proba(X)[0]
        red_prob = prob[1]  # probability of red winning
        blue_prob = prob[0]

        predictions[name] = {"red_prob": red_prob, "blue_prob": blue_prob}

        winner = red_name if red_prob > 0.5 else blue_name
        conf = max(red_prob, blue_prob)
        conf_label = "HIGH" if conf > 0.7 else "MEDIUM" if conf > 0.6 else "LOW"

        print(f"\n   {name}:")
        print(f"   {red_name}: {red_prob:.1%} | {blue_name}: {blue_prob:.1%}")
        print(f"   >> Predicted winner: {winner} ({conf_label} confidence)")

    # ── Ensemble (average all models) ────────────────────────────
    avg_red = np.mean([p["red_prob"] for p in predictions.values()])
    avg_blue = 1 - avg_red

    print(f"\n{'=' * 60}")
    print(f"{'RAW MODEL PREDICTION (ENSEMBLE AVERAGE)':^60}")
    print(f"{'=' * 60}")
    print(f"\n   {red_name}: {avg_red:.1%}")
    print(f"   {blue_name}: {avg_blue:.1%}")

    # ── Contextual adjustments ───────────────────────────────────
    red_total_penalty = sum(a["penalty"] for a in red_adjustments.values())
    blue_total_penalty = sum(a["penalty"] for a in blue_adjustments.values())
    has_adjustments = red_total_penalty > 0 or blue_total_penalty > 0

    if has_adjustments:
        print(f"\n{'-' * 60}")
        print(f"{'CONTEXTUAL ADJUSTMENTS':^60}")
        print(f"{'-' * 60}")
        print(f"   (Factors NOT in training data — applied post-prediction)")

        if red_adjustments:
            print(f"\n   {red_name}:")
            for factor, info in red_adjustments.items():
                print(f"   [-] {factor}: {info['detail']}")
                print(f"       Impact: {info['impact']}")
                print(f"       Penalty: -{info['penalty']:.2f} log-odds")

        if blue_adjustments:
            print(f"\n   {blue_name}:")
            for factor, info in blue_adjustments.items():
                print(f"   [-] {factor}: {info['detail']}")
                print(f"       Impact: {info['impact']}")
                print(f"       Penalty: -{info['penalty']:.2f} log-odds")

        # Apply: red penalty hurts red, blue penalty hurts blue (helps red)
        net_red_penalty = red_total_penalty - blue_total_penalty
        adj_red = apply_adjustments_to_prob(avg_red, net_red_penalty)
        adj_blue = 1 - adj_red

        print(f"\n   Net adjustment: {red_name.split()[-1]} penalty = "
              f"{net_red_penalty:+.2f} log-odds")
        print(f"   Raw:      {red_name.split()[-1]} {avg_red:.1%} | "
              f"{blue_name.split()[-1]} {avg_blue:.1%}")
        print(f"   Adjusted: {red_name.split()[-1]} {adj_red:.1%} | "
              f"{blue_name.split()[-1]} {adj_blue:.1%}")
        print(f"   Shift:    {adj_red - avg_red:+.1%} for {red_name.split()[-1]}")
    else:
        adj_red = avg_red
        adj_blue = avg_blue

    # ── Final verdict ────────────────────────────────────────────
    final_winner = red_name if adj_red > 0.5 else blue_name
    final_conf = max(adj_red, adj_blue)
    conf_label = "HIGH" if final_conf > 0.7 else "MEDIUM" if final_conf > 0.6 else "LOW"

    print(f"\n{'=' * 60}")
    label = "FINAL PREDICTION (ADJUSTED)" if has_adjustments else "FINAL PREDICTION"
    print(f"{label:^60}")
    print(f"{'=' * 60}")
    print(f"\n   {red_name}: {adj_red:.1%}")
    print(f"   {blue_name}: {adj_blue:.1%}")
    print(f"\n   >> PREDICTED WINNER: {final_winner.upper()}")
    print(f"   >> CONFIDENCE: {conf_label} ({final_conf:.1%})")
    if has_adjustments:
        print(f"   >> NOTE: Includes contextual adjustments beyond model data")
    print(f"{'=' * 60}")

    # ── Key factors ──────────────────────────────────────────────
    print(f"\nKey Differentials Driving Prediction:")
    sorted_features = sorted(features.items(), key=lambda x: abs(x[1]) if isinstance(x[1], (int, float)) else 0, reverse=True)
    for feat_name, feat_val in sorted_features[:8]:
        if isinstance(feat_val, (int, float)) and feat_val != 0:
            direction = f"favors {red_name.split()[-1] if feat_val > 0 else blue_name.split()[-1]}"
            print(f"   - {feat_name}: {feat_val:+.2f} ({direction})")

    return predictions, avg_red, avg_blue, adj_red, adj_blue, features


def run_prediction(df, models, feature_cols):
    """Run the Chimaev vs Strickland prediction with contextual adjustments."""

    # ── Contextual factors for this fight ─────────────────────────
    # Khamzat Chimaev: cutting 21kg to make middleweight (185 lbs)
    # He walks around at ~97kg and is cutting to ~84kg (185 lbs)
    # This is an extreme cut that will affect cardio and durability
    chimaev_adjustments = compute_contextual_adjustments(
        fighter_name="Khamzat Chimaev",
        weight_cut_kg=21,
        fighting_below_natural=True,
    )

    # Strickland: natural middleweight, normal cut (~5-7kg)
    strickland_adjustments = compute_contextual_adjustments(
        fighter_name="Sean Strickland",
        weight_cut_kg=6,
        fighting_below_natural=False,
    )

    # Primary prediction: Chimaev in red corner
    predictions1, avg_red1, avg_blue1, adj_red1, adj_blue1, features1 = predict_fight(
        df, models, feature_cols,
        red_name="Khamzat Chimaev",
        blue_name="Sean Strickland",
        title_fight=1,
        division="middleweight",
        red_adjustments=chimaev_adjustments,
        blue_adjustments=strickland_adjustments,
    )

    # Sanity check: swap corners to verify model isn't corner-biased
    print(f"\n\n{'=' * 60}")
    print("CORNER INDEPENDENCE CHECK (swapped corners)")
    print(f"{'=' * 60}")

    predictions2, avg_red2, avg_blue2, adj_red2, adj_blue2, features2 = predict_fight(
        df, models, feature_cols,
        red_name="Sean Strickland",
        blue_name="Khamzat Chimaev",
        title_fight=1,
        division="middleweight",
        red_adjustments=strickland_adjustments,
        blue_adjustments=chimaev_adjustments,
    )

    # Compare (use adjusted probs for comparison)
    chimaev_prob_as_red = adj_red1
    chimaev_prob_as_blue = adj_blue2
    print(f"\nCorner Independence Analysis (adjusted):")
    print(f"   Chimaev win prob (as RED):  {chimaev_prob_as_red:.1%}")
    print(f"   Chimaev win prob (as BLUE): {chimaev_prob_as_blue:.1%}")
    print(f"   Difference: {abs(chimaev_prob_as_red - chimaev_prob_as_blue):.1%}")

    if abs(chimaev_prob_as_red - chimaev_prob_as_blue) < 0.1:
        print("   [OK] Model is reasonably corner-independent")
    else:
        print("   [WARN] Model shows some corner bias -- take prediction with a grain of salt")

    return predictions1, features1, adj_red1, adj_blue1
