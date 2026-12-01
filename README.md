# Quantitative-Analysis-of-Player-Impact-in-Soccer
# Soccer Analytics Projects

This repository contains a collection of soccer analytics projects inspired by concepts explored in David Sumpter's *Soccermatics* online course. The projects explore ways to quantify attacking contributions and evaluate how players and teams create scoring opportunities using soccer event data and statistical modeling.

The primary focus is on **Expected Threat (xT)**, including an implementation of the traditional position-based model and an extension toward an action-based framework that incorporates possession sequences and additional shot information.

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
│   └── possession_chains_new.py
│
└── README.md
```

## Projects

### 1. Position-Based Expected Threat (xT)

**Script:** `scripts/2425_epl_xT.py`

Implements a traditional position-based Expected Threat (xT) model to evaluate the attacking value of successful passes. The model can be applied to different competitions and seasons; the current implementation uses the 2024/25 English Premier League as an example.

The pitch is divided into a 16 × 12 grid, with each zone assigned an expected threat value based on the probabilities of progressing the ball, attempting a shot, and scoring from that position.

The model estimates xT iteratively by combining:

- **Move probability:** Probability of attempting a ball progression action rather than a shot from a given zone.
- **Shot probability:** Probability of attempting a shot from a given zone.
- **Goal probability:** Probability of scoring from a shot taken in that zone.
- **Transition probabilities:** Likelihood of moving the ball from one zone to another.

For each successful pass, the change in expected threat between its starting and ending positions is calculated. Positive xT contributions are then aggregated by player to generate a leaderboard of attacking contributions.

**Output:**
- `ENG-Premier League_topxT_2024.csv` – Player leaderboard ranked by cumulative xT added for the 2024/25 Premier League season.

### 2. Action-Based Expected Threat: Possession Chain Framework

**Script:** `scripts/possession_chains_new.py`

Explores an extension of Expected Threat (xT) modeling that evaluates attacking actions within the context of broader possession sequences, rather than relying solely on the starting and ending positions of individual actions.

A major component of this project involved preparing and standardizing event data from multiple sources to support action-based analysis.

Key components include:

- **Possession chain identification:** Groups consecutive match events into possession sequences, accounting for changes in possession, shots, fouls, offsides, and the ball leaving the field of play.
- **Shot data integration:** Matches corresponding shots across datasets using standardized player and match identifiers, timestamps, and spatial coordinates.
- **Fuzzy matching:** Uses Levenshtein and Jaro-Winkler similarity measures to resolve inconsistencies in player names and match schedules.
- **Expected goals enrichment:** Integrates existing xG values into shot events and develops supplementary statistical models to estimate values for unmatched shots.
- **Data validation:** Includes checks for shot matching, player identification, and match alignment across sources.

The project established a data-processing framework for further developing an action-based xT model, with an emphasis on resolving the data integration and standardization challenges involved in combining multiple sources of soccer event data.

## Helper Modules

The `helpers/` directory contains reusable functions shared across the main scripts.

| Module | Description |
|---|---|
| `possession_chains.py` | Identifies possession chains from sequential event data, assigning each action to a possession and tracking the team in possession. |
| `scrape_event_data.py` | Retrieves and formats match event data, supporting event-level and SPADL representations. Also caches retrieved data locally for reuse. |
| `utils.py` | Provides utility functions for player-name matching, match identification, date validation, and enriching shot events with xG information. |

## Technologies

- **Python**
- **Pandas & NumPy** – Data manipulation and numerical operations
- **Matplotlib & mplsoccer** – Data visualization and soccer pitch plotting
- **Statsmodels & Scikit-learn** – Statistical modeling
- **SoccerAction** – Converting event data into SPADL representations
- **Levenshtein & textdistance** – Fuzzy matching and string comparison

## Acknowledgments

These projects were inspired by concepts and modeling approaches explored through David Sumpter's *Soccermatics* online course. The implementations and extensions reflect my own exploration of applying these methods to contemporary soccer data.
