# Quantitative-Analysis-of-Player-Impact-in-Soccer

This repository contains a collection of soccer analytics projects inspired by concepts explored in David Sumpter's *Soccermatics* online course. The projects explore ways to quantify attacking contributions and evaluate scoring opportunities through Expected Threat (xT) modeling, pass-completion probability estimation, and multi-source event data integration.

The primary focus is on **Expected Threat (xT)**, including an implementation of the traditional position-based model and an extension toward an action-based framework that incorporates possession sequences and additional shot information. The repository also explores **pass-completion probability**, using event-level and spatial features to model the likelihood of a successful pass.

## Repository Structure
```text
.
├── helpers/
│   ├── possession_chains.py
│   ├── scrape_event_data.py
│   └── utils.py
│
├── scripts/
│   ├── 2425_epl_xT.py
│   ├── pass_completion_probability.py
│   └── possession_chains_new.py
│
├── models/
│   ├── best_pass_model.pkl
│   └── pass_model_no_spatial.pkl
│
├── ENG-Premier League_topxT_2024.csv
└── README.md
```

## Projects

### 1. Position-Based Expected Threat (xT)

**Script:** `scripts/2425_epl_xT.py`

Implements a traditional position-based Expected Threat (xT) model to evaluate the attacking value of successful passes. The model can be applied to different competitions and seasons; the current implementation uses the 2024/25 English Premier League as an example.

The pitch is divided into a 16 × 12 grid, with each zone assigned an expected threat value based on the probabilities of progressing the ball, attempting a shot, and scoring from that position.

Using a Markov-chain framework, the model iteratively estimates xT by combining:

- **Move probability:** Probability of attempting a ball progression action rather than a shot from a given zone.
- **Shot probability:** Probability of attempting a shot from a given zone.
- **Goal probability:** Probability of scoring from a shot taken in that zone.
- **Transition probabilities:** Probability of moving the ball from one zone to another through a successful progression action.

For each successful pass, the change in expected threat between its starting and ending positions is calculated. Positive xT contributions are then aggregated by player to generate a leaderboard of attacking contributions.

**Output:**

- `ENG-Premier League_topxT_2024.csv` – Player leaderboard ranked by cumulative xT added for the 2024/25 Premier League season.

### 2. Pass-Completion Probability Modeling

**Script:** `scripts/pass_completion_probability.py`

Uses an XGBoost classifier to estimate pass-completion probability, progressing from traditional event-level features to spatial information derived from StatsBomb 360 freeze-frame data. The current implementation uses **UEFA EURO 2024** data, but the framework can be adapted to other competitions with compatible event and freeze-frame data.

The project explores how the positions of nearby players can provide additional context for evaluating pass difficulty and the risk of an unsuccessful pass.

Two models are developed:

- **Traditional model:** Uses event-level features such as pass location, length, height, body part, and other pass characteristics.
- **Spatial model:** Extends the traditional feature set with spatial information, including distances to the five closest players near the pass destination and the three closest defenders to the passer.

The spatial features are inspired by William Spearman's pitch-control framework and capture both pressure around the intended receiver and defensive pressure on the passer.

Model performance is evaluated using classification metrics, including ROC-AUC and log loss, to assess the ability to distinguish between completed and unsuccessful passes and estimate pass-completion probabilities. Incorporating spatial features improved test-set ROC-AUC by approximately 0.03 and reduced log loss by approximately 19% compared with the traditional model.

**Models:**

- `models/pass_model_no_spatial.pkl` – XGBoost model trained using traditional event-level features.
- `models/best_pass_model.pkl` – XGBoost model incorporating additional spatial features.

### 3. Action-Based Expected Threat: Possession Chain Framework

**Script:** `scripts/possession_chains_new.py`

Explores an extension of Expected Threat (xT) modeling that evaluates attacking actions within the context of broader possession sequences, rather than relying solely on the starting and ending positions of individual actions.

A major component of this project involved preparing and standardizing event data from multiple sources to support action-based analysis.

Key components include:

- **Possession chain identification:** Groups consecutive match events into possession sequences, accounting for changes in possession, shots, fouls, offsides, and the ball leaving the field of play.
- **Shot data integration:** Matches corresponding shots across datasets using standardized player and match identifiers, timestamps, and spatial coordinates.
- **Fuzzy matching:** Uses Levenshtein and Jaro-Winkler similarity measures to resolve inconsistencies in player names and match schedules.
- **Expected goals enrichment:** Integrates existing xG values into shot events and develops supplementary statistical models to estimate values for unmatched shots.
- **Data validation:** Includes checks for shot matching, player identification, and match alignment across sources.

The matching process successfully linked over 99% of more than 10,000 shots across the two datasets. This work established a data-processing framework for action-based xT modeling, addressing the data integration and standardization challenges involved in combining multiple sources of soccer event data.

## Helper Modules

The `helpers/` directory contains reusable functions shared across the main scripts.

| **Module** | **Description** |
|---|---|
| `possession_chains.py` | Identifies possession chains from sequential event data, assigning each action to a possession and tracking the team in possession. |
| `scrape_event_data.py` | Retrieves and formats match event data, supporting event-level and SPADL representations. Also caches retrieved data locally for reuse. |
| `utils.py` | Provides utility functions for player-name matching, match identification, date validation, and enriching shot events with xG information. |

## Technologies

- **Python**
- **Pandas & NumPy** – Data manipulation and numerical operations
- **Matplotlib & mplsoccer** – Data visualization and soccer pitch plotting
- **XGBoost, Statsmodels & Scikit-learn** – Machine learning and statistical modeling
- **socceraction** – Converting event data into SPADL representations
- **Levenshtein & textdistance** – Fuzzy matching and string comparison

## Acknowledgments

These projects were inspired by concepts and modeling approaches explored through David Sumpter's *Soccermatics* online course. The implementations and extensions reflect my own exploration of applying these methods to contemporary soccer data.
