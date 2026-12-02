# Predicting promotion and relegation in LaLiga Hypermotion

**Master's Thesis** — Pedro Sarmiento
MSc in Artificial Intelligence · Universidad Internacional de La Rioja (UNIR) · 2026

**Status: completed.** Thesis submitted in 2026; this repository contains the full, reproducible code.

---

## Summary

An empirical comparison of seven predictive approaches for match results in LaLiga Hypermotion (Spain's second division), over 16 seasons (2010/11 – 2025/26), using the betting market's log-loss (~1.03) as the benchmark to beat.

The match-by-match predictions then feed Monte Carlo simulations (100,000 iterations per season) that estimate, for each team, the probability of direct promotion, promotion via playoff, staying up and relegation.

Models compared:

1. Double Poisson
2. Logistic regression
3. Random Forest
4. XGBoost
5. LightGBM
6. MLP

## Reproducing

### Requirements

- Python 3.11 or 3.12 (`pyenv` recommended).
- ~2 GB of disk space for the generated data and models.

### Installation

```bash
git clone https://github.com/Pedro-Sarmiento/Prediccion-de-ascensos-y-descensos-en-LaLiga-Hypermotion.git
cd Prediccion-de-ascensos-y-descensos-en-LaLiga-Hypermotion

python3.12 -m venv .venv
source .venv/bin/activate

make install-dev    # core + ML + JupyterLab
# make install-all  # includes PyTorch (notebook 08, heavy)
```

### Running

```bash
make notebook       # opens JupyterLab
```

Run the notebooks in numerical order:

1. **`00_eda.ipynb`** — initial exploration and dataset validation.
2. **`01_feature_engineering.ipynb`** — builds the 5 feature families (recent form, pre-matchday standing, Elo, market value, odds) and saves `data/features/dataset.parquet`.
3. **`02` – `07`** — one notebook per model: hyperparameters, training, metrics and persistence.
4. **`08_experimentos.ipynb`** — model comparison + Monte Carlo simulations + economic analysis.

---

## Data

| Source | Coverage |
|---|---|
| **football-data.co.uk** | SP2 2010/11 – 2025/26 (16 seasons, 7,337 matches) |
| **Transfermarkt** — standings after each matchday | 16 seasons × 42 matchdays (672 CSV files) |
| **Transfermarkt** — squads with market value | 16 seasons × ~22 teams × ~25 players |

## License

Repository published for academic purposes as part of the Master's Thesis defense. Data from football-data.co.uk is used under its public terms of use.

---

## Author

**Pedro Sarmiento**
Master's Thesis — MSc in Artificial Intelligence
Universidad Internacional de La Rioja (UNIR), 2026
