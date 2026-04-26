# Nordeus Data Science Challenge — Job Fair 2026

**Author:** Mihajlo Trifunovic  
**LinkedIn:** www.linkedin.com/in/mihajlo-trifunovic-49325321a  
**Email submission:** jobfair@nordeus.com

---

## Goal

Predicting the winner of association (clan) tournament matches in Top Eleven based on member statistics and historical match data.

---

## Repository Structure

```
├── data/
│   ├── member_stats_training.csv
│   ├── clan_matches_training.csv
│   ├── member_stats_test.csv
│   └── clan_matches_test.csv
├── first notebook/
│   └── nordeus_predictions.ipynb  
├── nordeus_preidvtions1.ipynb          # All code — analysis, model, bonus task
├── clan_winner_predictions.csv
└── README.md
```

---

## Approach

### 1. Feature Engineering

Instead of simply aggregating clan-level statistics, we simulated the actual game mechanics:

**Weighted quality**: directly models the tournament mechanic (stars × multiplier per player):
```python
weighted_quality = (avg_stars_top_11_players * clan_multiplier).sum()
```

**Matchup simulation**: players are paired by quality (best vs best), and for each pair we compute the expected point contribution including the multiplier:
```python
expected_pts = P(win) * 3 * clan_multiplier  # summed across all 6 players
```

**Heuristic features:**
- `diff_vulnerability` how many "costly" losses a clan expects (high multiplier + weak stars)
- `diff_mult_efficiency`  what % of multiplier potential a clan actually converts
- `optimal_swap_gain`  simulation of the optimal Home team matchup reordering
- `diff_gini_stars` clan heterogeneity (one strong player vs a balanced lineup)

### 2. Model

An ensemble of XGBoost + LightGBM with soft voting (average of predicted probabilities):

| Model | CV Accuracy |
|-------|------------|
| XGBoost | 0.5663 |
| LightGBM | 0.5629 |
| **Ensemble** | **~0.565** |

Cross-validation was performed using `GroupKFold(n_splits=5)` grouped by `clan_1_id` to prevent data leakage between folds.

### 3. Most Important Predictors

Based on feature importances and correlation with the target:

| Feature | Correlation with winner |
|---------|------------------------|
| diff_training_bonus_mean | 0.186 |
| diff_activity_7 | 0.148 |
| expected_score_diff | 0.147 |
| diff_stars_mean | 0.143 |
| diff_weighted_quality | 0.136 |

---

## Key Insights from Analysis

### Temporal Mismatch Between Datasets

The analysis revealed a fundamental data limitation: the `clan_multiplier` values in `member_stats` do not correspond to the multipliers used in the actual matches.

Clans in `clan_matches` regularly achieve scores that far exceed the theoretical maximum calculated from their current multipliers. The maximum observed efficiency was **6.25x the theoretical maximum**, which is physically impossible under the game rules.

Most likely explanation: `member_stats` is a current snapshot of player state, while the matches in `clan_matches` were played in previous seasons when players had different multipliers (which change each season based on League results).

This inherently limits the model's predictive power since the core game mechanic (clan_multiplier) is inconsistent across the two datasets.

### Why Accuracy Is Around 57%

Beyond the temporal mismatch, there are additional reasons:
- Home team tactical decisions (changing the default matchup order) are not available in the dataset
- Luck in individual matches
- All correlations between features and match outcome are below 0.19, signal exists but is weak

The naive baseline (predicting the winner solely based on weighted quality) achieves **55.7% accuracy**, suggesting the natural predictability ceiling of this problem is close to the results obtained.

---

## Bonus: Smart Clan Advisor

An advisory system was implemented that, given a clan and an opponent:

1. **Identifies inactive players** who hurt the clan by likely not playing matches
2. **Prioritizes issues by impact**: players with higher multipliers get higher priority since their losses cost more points
3. **Provides concrete actionable advice** per player (increase training bonus, be more active, buy better players)
4. **Identifies the Quick Win**: the single improvement that most shifts the odds of winning

### Example Output

```
ANALYSIS: clan_19283 vs clan_42497
Your clan  | Stars: 5.13 | Multiplier sum: 13
Opponent   | Stars: 6.57 | Multiplier sum: 17
Assessment : UNDERDOG ✗

QUICK WIN: Focus on player user_43733 (x3 multiplier)

user_43733 | Stars: 3.51 | Multiplier: x3 | Estimated impact: 18 pt
    Losing direct matchup: Your stars: 3.51 vs opponent: 5.82
    Increase training bonus (currently 0.0, average is 8.2)
    Inactive player: Has not been active for 12 days
    Contact this player — inactive players do not play matches
```

The advisor was tested on three scenarios: favorite, even matchup, and underdog.

---

## Tech Stack

- Python 3.x
- pandas, numpy
- scikit-learn
- XGBoost, LightGBM

---

## Note

Test data was verified and is consistent with training data — no clans are missing from member stats, and there are no NaN values.
