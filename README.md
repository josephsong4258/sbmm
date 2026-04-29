# SBMM Network Simulation

Class project on social networks. Simulates player-vs-player networks that
emerge from two matchmaking strategies in competitive video games and
analyzes them with standard graph-theory metrics.

- **SBMM (Skill-Based Matchmaking)** — players paired with others of similar skill
- **Random Matchmaking** — players paired without regard for skill

The script builds a graph (nodes = players, edges = "shared a match"),
computes degree distribution, clustering, betweenness, average path length,
and Louvain communities, then saves side-by-side visualizations.

## Setup

Requires Python 3.10+.

```bash
# 1. clone
git clone <your-repo-url>
cd pythonProject5

# 2. create a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. install dependencies
pip install -r requirements.txt
```

## Run

```bash
python sbmm_simulation.py
```

Outputs land in `./output/` as PNG charts plus `metrics_summary.csv`.

## Configuration

Tunable knobs are at the top of `sbmm_simulation.py`:
`N_PLAYERS`, `PLAYERS_PER_MATCH`, `N_ROUNDS`, `SKILL_MEAN`, `SKILL_SD`,
`SBMM_JITTER`, `RNG_SEED`.
