# 🥊 UFC Fight Outcome Predictor

### Khamzat Chimaev vs Sean Strickland — UFC Middleweight Championship

A machine learning pipeline that predicts UFC fight outcomes using 8,000+ historical fights, with a **post-prediction contextual adjustment system** that accounts for real-world factors like extreme weight cuts.

---

## The Weight Cut Story

While watching the weigh-ins, it clicked — Khamzat Chimaev was cutting **21 kilograms** to make middleweight. That's more than double the normal range (5-10 kg). For a fighter whose entire game is built on **wrestling** — the most cardio-intensive discipline in MMA — this kind of drain doesn't just affect stamina, it threatens his biggest weapon.

No historical dataset captures this. So we built a **log-odds adjustment system** that sits on top of the model's prediction, transparently showing what the data says vs. what the context says.

---

## Prediction Results

### Raw Model Output (Data Only)
| Model | Chimaev | Strickland |
|-------|:-------:|:----------:|
| Random Forest | 71.2% | 28.8% |
| XGBoost | 89.1% | 10.9% |
| **Ensemble** | **80.1%** | **19.9%** |

### After Weight Cut Adjustment
| Factor | Penalty | Impact |
|--------|:-------:|--------|
| 21kg Weight Cut | -0.65 log-odds | Reduced cardio, chin durability, late-round power |
| Below Natural Weight Class | -0.10 log-odds | Compounded drain from cutting beyond optimal range |

| | Chimaev | Strickland | Confidence |
|---|:-------:|:----------:|:----------:|
| **Raw Model** | 80.1% | 19.9% | HIGH |
| **Adjusted** | **65.5%** | **34.5%** | **MEDIUM** |

> **Predicted Winner: Khamzat Chimaev** — but the 21kg weight cut drops confidence from HIGH to MEDIUM, shifting the probability **14.7 percentage points** against him.

---

## Visualizations

### Weight Cut Impact — Raw vs Adjusted
![Weight Cut Impact](outputs/plots/weight_cut_impact.png)

### Weight Cut Waterfall — Step-by-Step Breakdown
![Weight Cut Waterfall](outputs/plots/weight_cut_waterfall.png)

### Fighter Comparison Radar
![Fighter Radar](outputs/plots/fighter_radar.png)

### Prediction Card
![Prediction Card](outputs/plots/prediction_card.png)

---

## How It Works

### Pipeline (6 Phases)
1. **Data Cleaning** — Parse 8,190 UFC fights, handle missing values, normalize divisions
2. **Feature Engineering** — Rolling 5-fight averages, Red−Blue differentials, stance matchup encoding
3. **Model Training** — Random Forest + XGBoost with time-based train/test split (pre/post 2024)
4. **Evaluation** — Cross-validated AUC, confusion matrix, feature importance ranking
5. **Prediction** — Build matchup feature vector + apply contextual adjustments (weight cut)
6. **Visualization** — Dark-themed publication-quality charts

### Weight Cut Adjustment Method
The model can't account for fight-specific factors like weight cuts (they're not in the training data). Instead, we apply a **post-prediction log-odds shift**:

```
logodds = log(p / (1 - p))           # convert probability to logit space
adjusted = logodds - penalty          # apply calibrated penalty
final_prob = 1 / (1 + exp(-adjusted)) # convert back to probability
```

The penalty follows a **sigmoid curve** — no penalty below 7 kg (normal range), ramps up through 12-18 kg (severe), and saturates around 25 kg. A 21 kg cut maps to a **0.65 log-odds penalty** (~12% probability shift at 50/50).

This matters even more for Khamzat because wrestling demands elite cardio — explosive takedowns, cage grinding, top control, and scrambles all drain energy rapidly. A compromised gas tank turns his biggest weapon into a liability.

---

## Project Structure

```
├── main.py                      # Pipeline entry point
├── src/
│   ├── data_preprocessing.py    # Phase 1: Data cleaning
│   ├── feature_engineering.py   # Phase 2: Feature construction
│   ├── model_training.py        # Phase 3-4: Training & evaluation
│   ├── prediction.py            # Phase 5: Prediction + weight cut adjustment
│   └── visualizations.py        # Phase 6: Charts & plots
├── outputs/
│   └── plots/                   # Generated visualizations
├── UFC.csv                      # Master dataset (8,000+ fights)
├── requirements.txt
└── .gitignore
```

---

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

**Output:**
```
>> PREDICTED WINNER: KHAMZAT CHIMAEV
>> CONFIDENCE: MEDIUM (65.5%)
>> NOTE: Includes contextual adjustments beyond model data
```

---

## Tech Stack

Python · XGBoost · Random Forest · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn
