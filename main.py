"""
UFC FIGHT OUTCOME PREDICTOR - MAIN PIPELINE
Predicting: Khamzat Chimaev vs Sean Strickland
"""

import sys
import os
import warnings
import time

warnings.filterwarnings("ignore")

# Resolve paths relative to this file's location (works from any CWD)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from model_training import run_training_pipeline
from prediction import run_prediction
from visualizations import generate_all_plots


def main():
    start_time = time.time()

    print("=" * 60)
    print(" UFC FIGHT OUTCOME PREDICTOR")
    print("   Khamzat Chimaev vs Sean Strickland")
    print("   UFC Middleweight Championship")
    print("=" * 60)

    # Phase 1-4: Data -> Features -> Training -> Evaluation
    data_path = BASE_DIR
    output_path = os.path.join(data_path, "outputs")

    df, X, y, feature_cols, models, results, best_name = \
        run_training_pipeline(data_path, output_path)

    # Phase 5: Prediction (includes contextual adjustments like weight cut)
    predictions, features, adj_red, adj_blue = run_prediction(df, models, feature_cols)

    # Phase 6: Visualizations (use adjusted probabilities)
    plot_path = os.path.join(output_path, "plots")
    generate_all_plots(
        df, models, feature_cols, results, best_name,
        predictions, "Khamzat Chimaev", "Sean Strickland",
        adj_red, adj_blue, plot_path
    )

    # Done
    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"PIPELINE COMPLETE in {elapsed:.1f} seconds")
    print("=" * 60)
    print(f"\nOutputs saved to: {output_path}/")
    print(f"   Plots: {plot_path}/")
    print(f"   Model: {output_path}/model/")


if __name__ == "__main__":
    main()
