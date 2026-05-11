"""
Phase 1: Data Cleaning & Preprocessing
UFC Fight Outcome Predictor — Chimaev vs Strickland
"""

import pandas as pd
import numpy as np
from datetime import datetime


def load_and_clean_data(data_path: str = ".") -> pd.DataFrame:
    """
    Load UFC.csv and perform all cleaning steps.
    Returns a cleaned DataFrame ready for feature engineering.
    """
    print("=" * 60)
    print("PHASE 1: DATA CLEANING & PREPROCESSING")
    print("=" * 60)

    # ── Load master dataset ──────────────────────────────────────
    df = pd.read_csv(f"{data_path}/UFC.csv")
    print(f"\n[OK] Loaded UFC.csv: {df.shape[0]} fights, {df.shape[1]} columns")

    # ── Step 1: Fix date column ──────────────────────────────────
    df["date"] = pd.to_datetime(df["date"], format="%Y/%m/%d")
    df = df.sort_values("date").reset_index(drop=True)
    print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")

    # ── Step 2: Drop draws / no-contests ─────────────────────────
    n_before = len(df)
    df = df.dropna(subset=["winner"]).reset_index(drop=True)
    print(f"Dropped {n_before - len(df)} draws/NC -> {len(df)} fights remaining")

    # ── Step 3: Create binary target ─────────────────────────────
    # 1 = red corner (r_name) wins, 0 = blue corner (b_name) wins
    df["target"] = (df["winner"] == df["r_name"]).astype(int)
    print(f"Target distribution: Red wins {df['target'].mean():.1%}, "
          f"Blue wins {1 - df['target'].mean():.1%}")

    # ── Step 4: Compute fighter ages ─────────────────────────────
    df["r_dob"] = pd.to_datetime(df["r_dob"], format="%Y/%m/%d", errors="coerce")
    df["b_dob"] = pd.to_datetime(df["b_dob"], format="%Y/%m/%d", errors="coerce")
    df["r_age"] = (df["date"] - df["r_dob"]).dt.days / 365.25
    df["b_age"] = (df["date"] - df["b_dob"]).dt.days / 365.25
    print(f"Computed fighter ages (avg R: {df['r_age'].mean():.1f}, "
          f"avg B: {df['b_age'].mean():.1f})")

    # ── Step 5: Handle NaN values ────────────────────────────────
    # Accuracy columns: NaN when 0 attempts → fill with 0
    acc_cols = [c for c in df.columns if "_acc" in c and c not in ["r_str_acc", "b_str_acc"]]
    df[acc_cols] = df[acc_cols].fillna(0)

    # Percentage columns: NaN when 0 landed → fill with 0
    pct_cols = [c for c in df.columns if "_per" in c]
    df[pct_cols] = df[pct_cols].fillna(0)

    # Control time: NaN → 0
    df["r_ctrl"] = df["r_ctrl"].fillna(0)
    df["b_ctrl"] = df["b_ctrl"].fillna(0)

    # Reach: impute with division median
    for prefix in ["r_", "b_"]:
        col = f"{prefix}reach"
        if df[col].isna().any():
            medians = df.groupby("division")[col].transform("median")
            df[col] = df[col].fillna(medians)
            # If still NaN (entire division missing), use global median
            df[col] = df[col].fillna(df[col].median())

    # Height: same approach
    for prefix in ["r_", "b_"]:
        col = f"{prefix}height"
        if df[col].isna().any():
            medians = df.groupby("division")[col].transform("median")
            df[col] = df[col].fillna(medians)
            df[col] = df[col].fillna(df[col].median())

    # Total rounds: fill NaN with 3 (standard fight)
    df["total_rounds"] = df["total_rounds"].fillna(3)

    remaining_nulls = df.isnull().sum()
    important_nulls = remaining_nulls[remaining_nulls > 0]
    if len(important_nulls) > 0:
        print(f"[WARN] Remaining nulls in {len(important_nulls)} columns "
              f"(max: {important_nulls.max()} in '{important_nulls.idxmax()}')")
    else:
        print("[OK] No remaining null values")

    # ── Step 6: Normalize division names ─────────────────────────
    # Map tournament/interim/catch weight to standard divisions
    division_map = {
        "interim heavyweight": "heavyweight",
        "interim featherweight": "featherweight",
        "interim bantamweight": "bantamweight",
        "interim lightweight": "lightweight",
        "interim welterweight": "welterweight",
        "interim middleweight": "middleweight",
        "interim light heavyweight": "light heavyweight",
        "interim flyweight": "flyweight",
        "superfight championship": "heavyweight",
        "super heavyweight": "heavyweight",
        "open weight": "heavyweight",
    }
    # Map any tournament division to the base division
    for div in df["division"].unique():
        if "tournament" in div.lower():
            for base in ["lightweight", "welterweight", "middleweight",
                         "featherweight", "bantamweight", "flyweight",
                         "light heavyweight", "heavyweight",
                         "women's strawweight", "women's flyweight",
                         "women's bantamweight", "women's featherweight"]:
                if base in div.lower():
                    division_map[div] = base
                    break

    df["division_clean"] = df["division"].map(division_map).fillna(df["division"])
    n_divs = df["division_clean"].nunique()
    print(f"Normalized divisions: {df['division'].nunique()} -> {n_divs} categories")

    print(f"\n[OK] Cleaning complete: {df.shape[0]} fights, {df.shape[1]} columns")
    return df


def get_fighter_fight_history(df: pd.DataFrame) -> dict:
    """
    Build a chronological fight history for every fighter.
    Returns a dict: fighter_name → list of fight row indices (sorted by date).
    """
    history = {}
    for idx, row in df.iterrows():
        for name_col in ["r_name", "b_name"]:
            name = row[name_col]
            if name not in history:
                history[name] = []
            history[name].append(idx)

    # Sort each fighter's history by date
    for name in history:
        history[name] = sorted(history[name], key=lambda i: df.loc[i, "date"])

    return history


if __name__ == "__main__":
    df = load_and_clean_data()
    print(f"\nSample row:\n{df.iloc[0][['date', 'r_name', 'b_name', 'division_clean', 'target']]}")
