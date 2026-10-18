# Who Wins the NBA Title? A Statistical Look at the "MVP Curse"

**Question.** Teams with the regular-season MVP win the championship only 39% of the time. Is there an "MVP curse", or does having the MVP simply not matter once you account for how good the team is?

**Answer.** There is no curse, and no bonus either. Once regular-season team strength is controlled for, the MVP indicator has an odds ratio of **1.02 (95% CI 0.45–2.41)**, likelihood-ratio test **p = 0.96**, and adding it makes out-of-sample predictions slightly *worse*. The MVP's team wins about as often as its record says it should.

![Model comparison](figures/model_comparison.png)

## Data

| | |
|---|---|
| Source | [FiveThirtyEight NBA Elo](https://github.com/fivethirtyeight/data/tree/master/nba-elo): ~59,000 NBA games, 1947–2015 |
| Unit of analysis | one row per **playoff team per season**: 747 team-seasons, 60 seasons (1956–2015) |
| Target | `is_champion`, exactly one per season |
| MVP | joined from a hand-collected MVP table (`data/mvp_raw.csv`) |

All features are computed from **regular-season games only**, so nothing from the playoffs leaks into the model:

| Feature | Meaning |
|---|---|
| `elo_end` | Elo rating after the last regular-season game |
| `point_diff` | average margin of victory |
| `win_pct`, `win_pct_last20` | season record, and record over the final 20 games |
| `opp_elo_avg` | strength of schedule |
| `prev_playoff_wins` | playoff wins in the previous season (experience) |
| `has_mvp` | the regular-season MVP plays for this team |

Continuous features are **standardised within each season**, since league size, schedule length and scoring changed a lot over 60 years.

**Data-quality notes.** The original MVP table had rows for 1951–1955, but the MVP award starts in 1955–56, so those rows are dropped. Its `MVP status` column is also shifted by one season (e.g. 2012 LeBron/Heat is marked "Not reached Final"), so it is not used; the outcome is recomputed from the game data.

## Method

**Model.** A **conditional logit** (multinomial choice model) written from scratch in `src/model.py`. Within each season, the probability that team *i* is champion is

$$P(i \mid s) = \frac{\exp(x_i^\top\beta)}{\sum_{j \in s}\exp(x_j^\top\beta)}$$

This fits the structure of the problem: exactly one champion per season, and the probabilities in a season sum to 1. It is fitted by L-BFGS with an analytic gradient and L2 penalty (λ = 1, fixed in advance, not tuned on the test data).

**Comparisons.** Uniform guess, best record, highest Elo, scikit-learn logistic regression and random forest (probabilities renormalised within season), and Elo-only conditional logit.

**Validation.** With only 60 champions, a random 80/20 split is too noisy and lets seasons leak across folds. Two schemes are used instead:
- **Leave-one-season-out** (60 folds)
- **Rolling origin**: predict 1976–2015, each season trained only on earlier seasons

**Metrics.** Top-1 accuracy (with random tie-breaking), and **log loss on the actual champion**, which rewards well-calibrated probabilities rather than just picking the favourite.

## Results

| Leave-one-season-out | Top-1 accuracy | Log loss |
|---|---|---|
| Uniform (random playoff team) | 9% | 2.45 |
| Best regular-season record | 48% | n/a |
| Highest end-of-season Elo | 52% | n/a |
| Random forest | 48% | 1.76 |
| Conditional logit (Elo only) | 52% | 1.70 |
| Logistic regression | 50% | 1.43 |
| **Conditional logit** | **50%** | **1.45** |
| Conditional logit + MVP | 47% | 1.48 |

1. **Picking the favourite is hard to beat.** Top-1 accuracy tops out at about 50% for every sensible method. The value of the multivariate model is in the **probabilities**: log loss falls 41% vs. a uniform guess and **15% vs. Elo alone**.
2. **The random forest overfits.** With 747 rows and 60 positives it is the worst-calibrated model.
3. **Win percentage and playoff experience carry the signal**, conditional on the rest; Elo and point differential are strongly collinear with win percentage, hence their wide intervals.
4. **The MVP adds nothing.** MVPs are on the best-record team 64% of the time, which fully explains why their teams often win.

![Coefficients](figures/coefficients.png)

| MVP test | Value |
|---|---|
| Odds ratio, `has_mvp`, controlling for team strength | 1.02 (95% season-block bootstrap CI 0.45–2.41) |
| Likelihood-ratio test, χ²(1) | 0.00, p = 0.96 |
| Change in out-of-sample log loss from adding MVP (LOSO) | +0.021 (95% CI +0.013 to +0.029), i.e. worse |

The model is reasonably calibrated: across probability bins, predicted and observed title rates line up closely (e.g. teams given ~65% win ~63% of the time).

![Calibration](figures/calibration.png)

## Limitations

- 60 champions is a small sample; intervals are wide and stated throughout.
- Injuries, trades and playoff matchups are not modelled.
- Data ends in 2015 (last season in the FiveThirtyEight file).

## Run it

```bash
pip install -r requirements.txt
python src/build_dataset.py   # downloads the game data (18 MB) and builds data/team_seasons.csv
python src/run_analysis.py    # models, tests, figures and results.json (~4 min, mostly the bootstrap)
```

```
src/build_dataset.py   feature engineering from game-level data
src/model.py           conditional logit (from scratch, NumPy/SciPy)
src/run_analysis.py    evaluation, MVP test, figures
data/team_seasons.csv  final modelling dataset
results.json           every number in this README
```
