"""
Phase 2: Feature Engineering
UFC Fight Outcome Predictor — Chimaev vs Strickland

This is where the magic happens. We transform raw fight stats into
predictive features using rolling averages, differentials, and matchup encoding.
"""

import pandas as pd
import numpy as np
from data_preprocessing import load_and_clean_data, get_fighter_fight_history


# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
ROLLING_WINDOW = 5  # Number of past fights to average over

# Per-fight stats we'll compute rolling averages for
ROLLING_STAT_COLS = [
    "sig_str_landed", "sig_str_atmpted", "sig_str_acc",
    "total_str_landed", "total_str_atmpted",
    "td_landed", "td_atmpted", "td_acc",
    "sub_att", "ctrl", "kd",
    "head_landed", "body_landed", "leg_landed",
    "dist_landed", "clinch_landed", "ground_landed",
]

# Career-level stats (already in the dataset as career averages)
CAREER_STAT_COLS = [
    "splm", "str_acc", "sapm", "str_def",
    "td_avg", "td_avg_acc", "td_def", "sub_avg",
]

# Physical attributes
PHYSICAL_COLS = ["height", "reach", "age"]


def _get_fighter_stats_in_fight(df: pd.DataFrame, idx: int, prefix: str) -> dict:
    """Extract a fighter's per-fight stats from a single fight row."""
    stats = {}
    for col in ROLLING_STAT_COLS:
        stats[col] = df.loc[idx, f"{prefix}{col}"]
    # Also track if they won
    if prefix == "r_":
        stats["won"] = 1 if df.loc[idx, "target"] == 1 else 0
    else:
        stats["won"] = 1 if df.loc[idx, "target"] == 0 else 0
    # Track finish
    method = df.loc[idx, "method"]
    stats["finished"] = 1 if method in ["KO/TKO", "Submission"] and stats["won"] else 0
    return stats


def compute_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each fight, compute rolling averages of the last N fights
    for both the red and blue corner fighters.
    """
    print("\n" + "=" * 60)
    print("PHASE 2: FEATURE ENGINEERING")
    print("=" * 60)

    # Build fight history index
    print("\nBuilding fighter histories...")
    history = get_fighter_fight_history(df)
    print(f"   Tracked {len(history)} unique fighters")

    # Pre-collect all per-fight stats for each fighter
    print(f"Computing rolling averages (window={ROLLING_WINDOW})...")
    fighter_stats_cache = {}
    for name, fight_indices in history.items():
        fighter_stats_cache[name] = []
        for idx in fight_indices:
            prefix = "r_" if df.loc[idx, "r_name"] == name else "b_"
            fighter_stats_cache[name].append(
                _get_fighter_stats_in_fight(df, idx, prefix)
            )

    # Now compute rolling features for each fight
    rolling_features = []
    for idx in range(len(df)):
        row = df.iloc[idx]
        features = {}

        for prefix, name_col in [("r_", "r_name"), ("b_", "b_name")]:
            name = row[name_col]
            fight_list = history[name]
            # Find this fight's position in the fighter's history
            pos = fight_list.index(df.index[idx])
            # Get stats from previous fights (not including current)
            past_stats = fighter_stats_cache[name][max(0, pos - ROLLING_WINDOW):pos]

            if len(past_stats) > 0:
                past_df = pd.DataFrame(past_stats)
                for col in ROLLING_STAT_COLS:
                    features[f"{prefix}rolling_{col}"] = past_df[col].mean()
                features[f"{prefix}win_streak"] = _count_win_streak(past_stats)
                features[f"{prefix}finish_rate"] = past_df["finished"].mean()
                features[f"{prefix}num_past_fights"] = pos  # total fights before this one
            else:
                # First fight — no history, use 0
                for col in ROLLING_STAT_COLS:
                    features[f"{prefix}rolling_{col}"] = 0
                features[f"{prefix}win_streak"] = 0
                features[f"{prefix}finish_rate"] = 0
                features[f"{prefix}num_past_fights"] = 0

        rolling_features.append(features)

    rolling_df = pd.DataFrame(rolling_features, index=df.index)
    df = pd.concat([df, rolling_df], axis=1)
    print(f"   [OK] Added {len(rolling_df.columns)} rolling features")
    return df


def _count_win_streak(past_stats: list) -> int:
    """Count consecutive wins going backwards from most recent fight."""
    streak = 0
    for s in reversed(past_stats):
        if s["won"] == 1:
            streak += 1
        else:
            break
    return streak


def compute_differential_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Red - Blue differentials for physical, career, and rolling stats.
    This makes the model position-invariant (learns matchup, not corner).
    """
    print("\nComputing differential features...")

    # Physical differentials
    df["height_diff"] = df["r_height"] - df["b_height"]
    df["reach_diff"] = df["r_reach"] - df["b_reach"]
    df["age_diff"] = df["r_age"] - df["b_age"]
    print("   [OK] Physical diffs: height, reach, age")

    # Career stat differentials
    for col in CAREER_STAT_COLS:
        df[f"{col}_diff"] = df[f"r_{col}"] - df[f"b_{col}"]
    print(f"   [OK] Career stat diffs: {len(CAREER_STAT_COLS)} features")

    # Rolling stat differentials
    rolling_cols_added = []
    for col in ROLLING_STAT_COLS:
        diff_col = f"rolling_{col}_diff"
        df[diff_col] = df[f"r_rolling_{col}"] - df[f"b_rolling_{col}"]
        rolling_cols_added.append(diff_col)
    # Also win streak and finish rate diffs
    df["win_streak_diff"] = df["r_win_streak"] - df["b_win_streak"]
    df["finish_rate_diff"] = df["r_finish_rate"] - df["b_finish_rate"]
    df["experience_diff"] = df["r_num_past_fights"] - df["b_num_past_fights"]
    print(f"   [OK] Rolling stat diffs: {len(rolling_cols_added) + 3} features")

    return df


def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode stance matchup and division."""
    print("\nEncoding categorical features...")

    # Stance matchup
    df["r_stance"] = df["r_stance"].fillna("Unknown")
    df["b_stance"] = df["b_stance"].fillna("Unknown")
    df["stance_matchup"] = df["r_stance"] + "_vs_" + df["b_stance"]

    # One-hot encode stance matchup (top combos only)
    top_stances = df["stance_matchup"].value_counts().head(6).index
    for stance in top_stances:
        df[f"stance_{stance}"] = (df["stance_matchup"] == stance).astype(int)
    print(f"   [OK] Stance matchups encoded ({len(top_stances)} categories)")

    # Division encoding — use target encoding (average win rate per division)
    div_win_rate = df.groupby("division_clean")["target"].mean()
    df["division_encoded"] = df["division_clean"].map(div_win_rate)
    df["division_encoded"] = df["division_encoded"].fillna(df["target"].mean())
    print(f"   [OK] Division target-encoded")

    # Title fight flag (already binary)
    print(f"   [OK] Title fight flag included")

    return df


def get_feature_columns() -> list:
    """Return the final list of feature column names for modeling."""
    features = []

    # Physical differentials
    features += ["height_diff", "reach_diff", "age_diff"]

    # Career stat differentials
    features += [f"{col}_diff" for col in CAREER_STAT_COLS]

    # Rolling stat differentials
    features += [f"rolling_{col}_diff" for col in ROLLING_STAT_COLS]
    features += ["win_streak_diff", "finish_rate_diff", "experience_diff"]

    # Categorical
    features += ["division_encoded", "title_fight"]

    # Stance matchup dummies (added dynamically in encode step)
    # We'll add these in the pipeline

    return features


def build_feature_matrix(data_path: str = ".") -> tuple:
    """
    Full pipeline: clean → rolling → differentials → encode → feature matrix.
    Returns (df, X, y, feature_cols)
    """
    # Phase 1
    df = load_and_clean_data(data_path)

    # Phase 2
    df = compute_rolling_features(df)
    df = compute_differential_features(df)
    df = encode_categorical_features(df)

    # Get feature columns
    feature_cols = get_feature_columns()
    # Add stance dummies that were created (exclude the raw string column)
    stance_cols = [c for c in df.columns if c.startswith("stance_") and c != "stance_matchup"]
    feature_cols += stance_cols

    # Verify all columns exist
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        print(f"\n[WARN] Missing columns: {missing}")
        feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].values.astype(np.float64)
    y = df["target"].values

    # Handle any remaining NaN in features
    nan_count = np.isnan(X).sum()
    if nan_count > 0:
        print(f"\nFound {nan_count} NaN values in features, filling with 0")
        X = np.nan_to_num(X, nan=0.0)

    print(f"\n{'=' * 60}")
    print(f"FEATURE MATRIX READY")
    print(f"{'=' * 60}")
    print(f"Shape: {X.shape[0]} samples x {X.shape[1]} features")
    print(f"Target: {y.mean():.1%} red wins, {1 - y.mean():.1%} blue wins")
    print(f"\nFeature list ({len(feature_cols)} total):")
    for i, col in enumerate(feature_cols, 1):
        print(f"   {i:2d}. {col}")

    return df, X, y, feature_cols


if __name__ == "__main__":
    df, X, y, feature_cols = build_feature_matrix()
