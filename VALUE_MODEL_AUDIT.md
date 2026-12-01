# Value model: leakage and feature-degeneracy audit

Date: 2026-07-30. Data: 2,085 states from 90 battles, 66.57% win rate, regenerated
for this audit (`python eval/train_value_model.py generate 30`).

## Summary

The investigation was requested on three premises. **All three describe a state of
the repo that has already been fixed.** The stale artifact and the stale 0.822
number are real; the underlying defects in the code are not.

| Premise | Verdict |
|---|---|
| CV folds split states from one battle | **False** — already `GroupKFold` by battle |
| Battle-identity memorization inflates AUC | **Not measurable** — leakage worth +0.0064 AUC |
| Boost features are structurally dead | **Was true, now fixed** — both carry signal |

The honest headline: **clean grouped 5-fold ROC-AUC is 0.867 ± 0.052**, and it is
*higher* than the old 0.822, not lower. But with 90 battles the per-fold spread is
so wide that 0.822 and 0.867 are not distinguishable. See "What actually needs
fixing".

---

## Step 1 — How the CV split is constructed

Training script: `eval/train_value_model.py`.

The split is already grouped by battle. It was not necessary to take anything on
faith; the mechanism is explicit in three places:

- `train_value_model.py:47` — each logged row is written with
  `"battle": tag`, where `tag` is `battle.battle_tag`, one distinct value per battle.
- `train_value_model.py:89` — `groups = np.array([r.get("battle", f"legacy-{i}") ...])`.
- `train_value_model.py:108` — `GroupKFold(n_splits=n_splits).split(X, y, groups)`,
  with `n_splits = min(5, n_groups)` at line 103.

`GroupKFold` guarantees a group never spans folds, so all states from one battle
land in a single fold. There is no leakage to fix.

**Where 0.822 came from.** `README.md:28` already records it: the shipped
`models/value_model.joblib` predates the grouping and discounting fixes and was
scored with *ungrouped* 5-fold CV. The artifact corroborates this independently —
the old file unpickles as a bare `LogisticRegression`, whereas the current script
produces a `make_pipeline(StandardScaler(), LogisticRegression(...))`. It was
trained by an earlier version of this file. Its stored coefficients:

```
my_off_boosts    +0.00000
opp_off_boosts   +0.00000
```

Exactly zero, matching the README's note about two structurally dead features.

**Verification data did not exist.** `models/selfplay_data.jsonl` was absent from
the repo, so steps 2–4 had no numbers to report. It was regenerated against the
Showdown server on `localhost:8000` before proceeding. All 2,085 rows carry a
`battle` id; zero legacy rows.

## Step 2 — Fold logic

**No-op.** The requested `GroupKFold`-grouped-by-battle logic is what the script
already does, at 5 folds. Nothing was changed.

To measure what the leakage *would* have been worth, the old ungrouped regime was
deliberately reconstructed and compared. Single 5-fold split:

| Scheme | Fold AUCs | Mean |
|---|---|---|
| Ungrouped `KFold` (leaky) | 0.874, 0.852, 0.886, 0.892, 0.861 | **0.8731** |
| `GroupKFold` by battle | 0.891, 0.931, 0.773, 0.878, 0.861 | **0.8666** |
| `StratifiedGroupKFold` by battle | 0.902, 0.702, 0.897, 0.929, 0.894 | **0.8648** |

Repeated over 20 seeds × 5 folds to remove split noise:

```
grouped   (by battle): mean=0.8679 std=0.0626  95% CI [0.8564, 0.8757]
ungrouped (leaky)    : mean=0.8742 std=0.0140
leakage gap           = +0.0064
```

**The gap is +0.0064 against a fold-to-fold std of 0.0626** — an order of magnitude
smaller than the noise. Battle-identity memorization is not meaningfully occurring.

A direct probe agrees: battle identity explains only 16% of feature variance
(intraclass correlation 0.161, i.e. mean within-battle feature variance 0.839
against total 1.000). Features move enough *within* a battle that knowing which
battle a state came from tells the model little about its label.

## Step 3 — Feature degeneracy audit

```
feature             variance       std      mean     min     max  n_uniq   %NaN   %mode
---------------------------------------------------------------------------------------
my_hp                0.14286    0.3780    0.5639   0.000   1.000     923    0.0    27.0
opp_hp             0.0999489    0.3161    0.7148   0.000   1.000     101    0.0    41.5
my_alive           0.0619048    0.2488    0.6456   0.167   1.000       6    0.0    22.6
opp_alive          0.0751087    0.2741    0.5986   0.000   1.000       7    0.0    18.6
hp_total_diff        1.47837    1.2159    0.3000  -3.567   4.615    1367    0.0     9.7
my_best_dmg        0.0993281    0.3152    0.4118   0.000   1.000     884    0.0    18.1
opp_best_dmg       0.0474567    0.2178    0.1698   0.000   1.000     668    0.0    48.6
i_am_faster          0.24985    0.4999    0.5122   0.000   1.000       2    0.0    51.2
my_off_boosts      0.0514659    0.2269   -0.0073  -1.000   1.000      13    0.0    78.8
opp_off_boosts     0.0300345    0.1733   -0.0157  -1.167   1.000      14    0.0    87.5
my_ko_threat        0.193523    0.4399    0.2624   0.000   1.000       2    0.0    73.8
opp_ko_threat       0.101489    0.3186    0.1146   0.000   1.000       2    0.0    88.5
```

Correlation matrix (Pearson):

```
                   my_hp  opp_hp my_aliv opp_ali hp_tota my_best opp_bes i_am_fa my_off_ opp_off my_ko_t opp_ko_
my_hp              1.000   0.127   0.123   0.108   0.073   0.502   0.133   0.006  -0.049   0.042   0.224  -0.277
opp_hp             0.127   1.000   0.136   0.000  -0.084   0.094  -0.262  -0.074   0.032   0.047  -0.454  -0.137
my_alive           0.123   0.136   1.000   0.671   0.269   0.209  -0.081  -0.038   0.010   0.017   0.054   0.000
opp_alive          0.108   0.000   0.671   1.000  -0.488   0.113   0.021  -0.029   0.080  -0.042   0.078   0.004
hp_total_diff      0.073  -0.084   0.269  -0.488   1.000   0.053  -0.127   0.007  -0.107   0.082   0.065  -0.106
my_best_dmg        0.502   0.094   0.209   0.113   0.053   1.000   0.272  -0.044   0.183   0.005   0.588   0.090
opp_best_dmg       0.133  -0.262  -0.081   0.021  -0.127   0.272   1.000   0.030  -0.002   0.083   0.325   0.593
i_am_faster        0.006  -0.074  -0.038  -0.029   0.007  -0.044   0.030   1.000   0.029   0.028  -0.027   0.032
my_off_boosts     -0.049   0.032   0.010   0.080  -0.107   0.183  -0.002   0.029   1.000   0.002   0.068   0.044
opp_off_boosts     0.042   0.047   0.017  -0.042   0.082   0.005   0.083   0.028   0.002   1.000  -0.033   0.004
my_ko_threat       0.224  -0.454   0.054   0.078   0.065   0.588   0.325  -0.027   0.068  -0.033   1.000   0.114
opp_ko_threat     -0.277  -0.137   0.000   0.004  -0.106   0.090   0.593   0.032   0.044   0.004   0.114   1.000
```

**Structurally dead features: none.**

- No zero-variance or near-constant features. The lowest variance is
  `opp_off_boosts` at 0.0300, with 14 distinct values.
- No all-NaN or partially-NaN features. Missingness is 0.0% across all twelve.
- No perfect or near-perfect correlations. The strongest pair is
  `my_alive ~ opp_alive` at r=+0.671, then `my_best_dmg ~ my_ko_threat` at +0.588
  and `opp_best_dmg ~ opp_ko_threat` at +0.593. The latter two are expected —
  `*_ko_threat` is a threshold on `*_best_dmg` (`features.py:68-69`) — but at
  r≈0.59 the binarized version carries independent information and is not
  redundant.

**The boost features were dead, and are not any more.** The README's claim was
accurate for the shipped model, and the cause is visible in the code history.
`battle_to_state` constructs both sides with `boosts={}` (`features.py:82,90`),
so any implementation reading only `side.boosts` would return a constant 0. The
current `_offensive_boosts` (`features.py:32`) sums
`side.mon.boosts.get(k,0) + side.boosts.get(k,0)`, picking up live boosts from the
Pokémon itself. That fix is what produces the 13 and 14 distinct values observed
above. The dead-feature defect is already repaired in `bot/features.py`.

**Cleaned feature set = all 12.** Nothing qualified for removal.

## Step 4 — Retrain on the cleaned feature set

Because no feature was dropped, this is a retrain on all twelve. Run through the
unmodified training script (`python eval/train_value_model.py train`).

**Clean grouped 5-fold ROC-AUC: 0.867 ± 0.052**

Per-fold, `GroupKFold(5)` by battle:

| Fold | ROC-AUC | n_test |
|---|---|---|
| 1 | 0.8905 | 426 |
| 2 | 0.9314 | 416 |
| 3 | 0.7730 | 415 |
| 4 | 0.8776 | 414 |
| 5 | 0.8605 | 414 |
| **mean** | **0.8666** | |
| std | 0.0523 | |
| min / max | 0.7730 / 0.9314 | |

Under `StratifiedGroupKFold(5, shuffle=True, random_state=0)`: 0.9017, 0.7019,
0.8971, 0.9293, 0.8939 → mean 0.8648, std 0.0824. Identical on the cleaned set,
since the cleaned set is the full set.

Standardized coefficients from the refit model:

```
hp_total_diff    +2.064
my_alive         +0.462
opp_alive        -0.381
opp_off_boosts   -0.251
opp_ko_threat    -0.139
opp_best_dmg     +0.132
i_am_faster      +0.108
my_ko_threat     +0.098
opp_hp           +0.091
my_off_boosts    +0.086
my_hp            -0.079
my_best_dmg      -0.024
```

Both boost coefficients are now nonzero, confirming the `features.py` fix.

`models/value_model.joblib` was overwritten by this retrain — that is the training
script's normal behavior and was the point of step 4, but it means the previously
shipped 0.822-era artifact is gone. It is reproducible via `generate` + `train`.

---

## What actually needs fixing

The leakage hunt came up empty, but the audit surfaced a real problem in its place.

**The evaluation is too noisy to support any of these numbers.** Per-fold AUC
ranges from 0.70 to 0.93. The 95% CI on the grouped mean is [0.856, 0.876], and
that interval is itself estimated from only 90 battles. The difference between the
old 0.822 and the new 0.867 is well inside fold noise; neither number is precise
enough to quote as a model-quality claim, and comparing them is not meaningful.

Consequences worth acting on:

1. **Generate substantially more data before trusting any AUC.** `README.md:47`
   already recommends 10–50× more (`generate 200`). At 90 battles the grouped
   estimator has a std of 0.063 per fold; the ranking of two model variants cannot
   be resolved at that resolution.
2. **Prefer `StratifiedGroupKFold` over `GroupKFold`** at this sample size. The
   label is 66.57% wins, and plain `GroupKFold` balances only group sizes, not
   class distribution — hence the 0.773 fold. The script already guards for
   single-class folds (`train_value_model.py:109`), which is a symptom of the same
   issue. This is a robustness improvement, not a leakage fix.
3. **`hp_total_diff` dominates at +2.064**, roughly 4.5× the next coefficient, and
   is a linear combination of quantities also fed in separately (`my_hp`, `opp_hp`,
   and the two `*_alive` terms, per `features.py:62`). Worth checking whether the
   other HP features earn their place or are just absorbing collinear residue —
   note `my_hp` and `my_best_dmg` both carry small *negative* coefficients, which
   is not the sign you would expect on their own.

## Reproducing

```bash
python eval/train_value_model.py generate 30   # requires Showdown on localhost:8000
python eval/train_value_model.py train
```

The audit and repeated-CV scripts were standalone and did not import or modify
`eval/benchmark.py`, `eval/train_value_model.py`, or any player logic.
