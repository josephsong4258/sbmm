"""
SBMM Network Simulation - Class Project on Social Networks
==========================================================

Simulates the player-vs-player networks that emerge from two matchmaking
strategies in competitive video games and analyzes them with standard
graph-theory tools from class.

  1. SBMM (Skill-Based Matchmaking) - players are paired with others
     of similar skill rating.
  2. Random Matchmaking - players are paired without regard for skill.

Pipeline
--------
  generate players  -->  run many rounds of matchmaking
                     -->  build a graph (nodes = players,
                                         edges = "shared a match",
                                         weight = number of shared matches)
                     -->  compute social-network metrics
                     -->  save side-by-side visualizations

Course concepts demonstrated
----------------------------
  * Degree distribution
  * Clustering coefficient
  * Betweenness centrality.
  * Average shortest path length / small-world property
  * Community detection (Louvain) and modularity

Outputs land in ./output/ as PNG charts and a metrics_summary.csv.

Run:
    python sbmm_simulation.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns


# ======================================================================
# Configuration
# ======================================================================
N_PLAYERS         = 500    # size of the player pool
PLAYERS_PER_MATCH = 10     # 5v5 - every pair within a match becomes an edge
N_ROUNDS          = 25     # how many rounds of matchmaking we simulate
SKILL_MEAN        = 1500   # Elo-like rating mean
SKILL_SD          = 300    # rating spread
SBMM_JITTER       = 50     # rating noise inside the SBMM queue
                           #   smaller = tighter skill matching
RNG_SEED          = 42

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# ======================================================================
# Skill tiers - cosmetic groupings used to color-code the visuals
# ======================================================================
# (name, lower bound, upper bound, color)
TIERS = [
    ("Bronze",   -np.inf, 1200, "#cd7f32"),
    ("Silver",      1200, 1400, "#9e9e9e"),
    ("Gold",        1400, 1600, "#f1c40f"),
    ("Platinum",    1600, 1800, "#16a3b8"),
    ("Diamond",     1800, np.inf, "#7e57c2"),
]
TIER_NAMES  = [t[0] for t in TIERS]
TIER_COLOR  = {t[0]: t[3] for t in TIERS}


def assign_tier(rating: float) -> str:
    for name, lo, hi, _ in TIERS:
        if lo <= rating < hi:
            return name
    return "Unranked"


# ======================================================================
# 1. Player pool
# ======================================================================
def make_player_pool(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Sample N players whose skill ratings are drawn from N(mu, sigma)."""
    ratings = rng.normal(SKILL_MEAN, SKILL_SD, size=n)
    df = pd.DataFrame({
        "player_id":    np.arange(n),
        "skill":        ratings,
        "games_played": 0,
    })
    df["tier"] = df["skill"].apply(assign_tier)
    return df


# ======================================================================
# 2. Matchmaking strategies
# ======================================================================
def matchmake_sbmm(players: pd.DataFrame, rng: np.random.Generator) -> list[list[int]]:
    """
    SBMM: jitter each player's rating slightly (this stands in for the
    randomness of who is queueing at the same moment), sort by jittered
    rating, then group consecutive PLAYERS_PER_MATCH players into one match.
    The result is the tightest possible skill grouping while still being
    non-deterministic across rounds.
    """
    jittered = players["skill"].values + rng.uniform(
        -SBMM_JITTER, SBMM_JITTER, size=len(players))
    order = np.argsort(jittered)
    ids   = players["player_id"].values[order]
    return [list(ids[i:i + PLAYERS_PER_MATCH])
            for i in range(0, len(ids) - PLAYERS_PER_MATCH + 1, PLAYERS_PER_MATCH)]


def matchmake_random(players: pd.DataFrame, rng: np.random.Generator) -> list[list[int]]:
    """Random: shuffle the lobby and group consecutive players into matches."""
    ids = players["player_id"].values.copy()
    rng.shuffle(ids)
    return [list(ids[i:i + PLAYERS_PER_MATCH])
            for i in range(0, len(ids) - PLAYERS_PER_MATCH + 1, PLAYERS_PER_MATCH)]


# ======================================================================
# 3. Run simulation -> build graph
# ======================================================================
def simulate(players: pd.DataFrame, mode: str, rng: np.random.Generator) -> nx.Graph:
    """
    Run N_ROUNDS rounds of matchmaking under the given strategy.
    Return a weighted undirected graph:
        node          = player_id
        node attrs    = skill, tier
        edge          = the two players were in at least one shared match
        edge weight   = number of matches they shared
    """
    G = nx.Graph()
    for _, row in players.iterrows():
        G.add_node(int(row["player_id"]),
                   skill=float(row["skill"]),
                   tier=row["tier"])

    matchmaker = matchmake_sbmm if mode == "sbmm" else matchmake_random

    for _ in range(N_ROUNDS):
        for match in matchmaker(players, rng):
            # Every pair of players in this match gets an edge (a clique).
            for i in range(len(match)):
                for j in range(i + 1, len(match)):
                    a, b = match[i], match[j]
                    if G.has_edge(a, b):
                        G[a][b]["weight"] += 1
                    else:
                        G.add_edge(a, b, weight=1)
    return G


# ======================================================================
# 4. Network metrics
# ======================================================================
def network_metrics(G: nx.Graph) -> dict:
    """Compute the basket of social-network metrics we care about."""
    degrees = dict(G.degree())

    # Clustering coefficient: do my opponents tend to also play each other?
    avg_clustering = nx.average_clustering(G, weight=None)

    # Path length is only defined within a connected component, so
    # restrict to the largest connected component (LCC).
    lcc_nodes = max(nx.connected_components(G), key=len)
    G_lcc = G.subgraph(lcc_nodes).copy()
    avg_path = (nx.average_shortest_path_length(G_lcc)
                if len(G_lcc) > 1 else float("nan"))

    # Betweenness on N=500 with full pairs is ~O(N^3); approximate with
    # k sampled source nodes. The relative ordering still holds.
    btw = nx.betweenness_centrality(
        G, weight=None, k=min(120, len(G)), seed=RNG_SEED)

    # Community detection - the question we ask the algorithm is
    # "find groups that are densely connected internally". Louvain is
    # the standard choice and is implemented in networkx >= 3.0.
    communities = nx.community.louvain_communities(
        G, weight="weight", seed=RNG_SEED)
    modularity = nx.community.modularity(G, communities, weight="weight")

    return {
        "n_nodes":             G.number_of_nodes(),
        "n_edges":             G.number_of_edges(),
        "avg_degree":          float(np.mean(list(degrees.values()))),
        "density":             nx.density(G),
        "avg_clustering":      avg_clustering,
        "avg_path_length_lcc": avg_path,
        "n_lcc":               len(lcc_nodes),
        "n_communities":       len(communities),
        "modularity":          modularity,
        "degrees":             degrees,
        "betweenness":         btw,
        "communities":         communities,
    }


# ======================================================================
# 5. Visualizations
# ======================================================================
def _draw_one_network(G: nx.Graph, ax, title: str) -> None:
    # Spring layout on a weighted graph: heavier-weight edges pull nodes
    # together, so SBMM clusters should visually clump by skill.
    pos = nx.spring_layout(G, weight="weight",
                           seed=RNG_SEED, k=0.45, iterations=40)
    node_colors = [TIER_COLOR[G.nodes[n]["tier"]] for n in G.nodes()]
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.12,
                           width=0.3, edge_color="grey")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=22,
                           node_color=node_colors, linewidths=0)
    ax.set_title(title)
    ax.axis("off")


def plot_networks(G_sbmm: nx.Graph, G_random: nx.Graph) -> None:
    """The 'money shot' for the slide deck: side-by-side player networks."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    _draw_one_network(G_sbmm,   axes[0], "SBMM matchmaking")
    _draw_one_network(G_random, axes[1], "Random matchmaking")

    handles = [plt.Line2D([0], [0], marker="o", color="w",
                          markerfacecolor=TIER_COLOR[name],
                          markersize=9, label=name)
               for name in TIER_NAMES]
    fig.legend(handles=handles, loc="lower center",
               ncol=len(TIER_NAMES), frameon=False)
    fig.suptitle("Player network — nodes are players, edges mean "
                 "'shared a match', node color = skill tier", fontsize=13)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.savefig(OUTPUT_DIR / "01_network_diagrams.png", dpi=160)
    plt.close()


def plot_degree_distribution(m_sbmm: dict, m_random: dict) -> None:
    sbmm_d = list(m_sbmm["degrees"].values())
    rand_d = list(m_random["degrees"].values())

    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(0, max(max(sbmm_d), max(rand_d)) + 1, 35)
    ax.hist(sbmm_d, bins=bins, alpha=0.7, label="SBMM",   color="#1f77b4")
    ax.hist(rand_d, bins=bins, alpha=0.7, label="Random", color="#ff7f0e")
    ax.set_xlabel("Degree (number of unique opponents faced)")
    ax.set_ylabel("Number of players")
    ax.set_title("Degree distribution: SBMM concentrates a player's "
                 "matches on a small skill window;\nrandom matchmaking "
                 "spreads them across the entire pool")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_degree_distribution.png", dpi=160)
    plt.close()


def plot_metric_comparison(m_sbmm: dict, m_random: dict) -> pd.DataFrame:
    # (label, sbmm value, random value, one-line takeaway shown under the bars)
    metrics = [
        ("Avg. degree",      m_sbmm["avg_degree"],          m_random["avg_degree"],
         "unique opponents per player"),
        ("Density",          m_sbmm["density"],             m_random["density"],
         "fraction of all possible matchups realized"),
        ("Avg. clustering",  m_sbmm["avg_clustering"],      m_random["avg_clustering"],
         "do my opponents play each other? (higher = tighter cliques)"),
        ("Avg. path length", m_sbmm["avg_path_length_lcc"], m_random["avg_path_length_lcc"],
         "hops between two random players (small-world test)"),
        ("# Communities",    m_sbmm["n_communities"],       m_random["n_communities"],
         "Louvain-detected groups"),
        ("Modularity",       m_sbmm["modularity"],          m_random["modularity"],
         "how 'group-y' the network is (higher = clearer tiers)"),
    ]

    # Each metric gets its own panel so its y-axis can scale independently.
    # Without this, the avg-degree bars dwarf everything else.
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (label, sbmm_v, rand_v, sub) in zip(axes.flat, metrics):
        ax.bar(["SBMM", "Random"], [sbmm_v, rand_v],
               color=["#1f77b4", "#ff7f0e"])
        for i, v in enumerate([sbmm_v, rand_v]):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=10)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel(sub, fontsize=8, color="#555")
        ax.margins(y=0.18)

    fig.suptitle("Network metric comparison: SBMM vs random matchmaking",
                 fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUTPUT_DIR / "03_metrics_comparison.png", dpi=160)
    plt.close()

    return pd.DataFrame(
        [(m[0], m[1], m[2]) for m in metrics],
        columns=["metric", "SBMM", "Random"])


def plot_betweenness_vs_skill(G_sbmm: nx.Graph, G_random: nx.Graph,
                              m_sbmm: dict, m_random: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, G, m, label in [
        (axes[0], G_sbmm,   m_sbmm,   "SBMM"),
        (axes[1], G_random, m_random, "Random"),
    ]:
        skills = [G.nodes[n]["skill"]   for n in G.nodes()]
        bcs    = [m["betweenness"][n]   for n in G.nodes()]
        colors = [TIER_COLOR[G.nodes[n]["tier"]] for n in G.nodes()]
        ax.scatter(skills, bcs, c=colors, s=14, alpha=0.75, edgecolors="none")
        ax.set_xlabel("Skill rating")
        ax.set_title(f"{label}")

    axes[0].set_ylabel("Betweenness centrality")
    fig.suptitle("Betweenness vs. skill — under SBMM, mid-skill players "
                 "tend to bridge tiers; under random matchmaking the "
                 "graph is too uniform for bridges to matter",
                 fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(OUTPUT_DIR / "04_betweenness_vs_skill.png", dpi=160)
    plt.close()


def plot_community_vs_tier(G_sbmm: nx.Graph, m_sbmm: dict,
                           G_random: nx.Graph, m_random: dict) -> None:
    """Heatmap: do detected communities line up with skill tiers?"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, G, m, label in [
        (axes[0], G_sbmm,   m_sbmm,   "SBMM"),
        (axes[1], G_random, m_random, "Random"),
    ]:
        # Map every node to its detected community id.
        comm_id = {n: i for i, comm in enumerate(m["communities"]) for n in comm}

        # Re-label communities so they appear in the heatmap sorted by
        # average skill (low -> high). Makes the matrix easier to read.
        sorted_idx = sorted(
            range(len(m["communities"])),
            key=lambda i: np.mean([G.nodes[n]["skill"]
                                   for n in m["communities"][i]]))
        relabel = {old: new for new, old in enumerate(sorted_idx)}

        rows = [(G.nodes[n]["tier"], relabel[comm_id[n]]) for n in G.nodes()]
        df = pd.DataFrame(rows, columns=["tier", "community"])
        ct = pd.crosstab(df["tier"], df["community"])
        ct = ct.reindex([t for t in TIER_NAMES if t in ct.index])

        sns.heatmap(ct, annot=True, fmt="d", cmap="Blues",
                    cbar=False, ax=ax)
        ax.set_title(f"{label}: # players per (tier, community)")
        ax.set_xlabel("Detected community  (sorted by avg. skill →)")
        ax.set_ylabel("Skill tier" if label == "SBMM" else "")

    fig.suptitle("Do Louvain communities recover skill tiers? "
                 "A diagonal pattern means yes.", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(OUTPUT_DIR / "05_community_vs_tier.png", dpi=160)
    plt.close()


def plot_skill_distribution(players: pd.DataFrame) -> None:
    """A simple sanity-check histogram of the player-pool skill distribution."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for tier in TIER_NAMES:
        sub = players[players["tier"] == tier]
        if len(sub):
            ax.hist(sub["skill"], bins=25, alpha=0.85,
                    color=TIER_COLOR[tier], label=tier)
    ax.set_xlabel("Skill rating")
    ax.set_ylabel("Number of players")
    ax.set_title(f"Player pool: {len(players)} players, "
                 f"skills ~ N({SKILL_MEAN}, {SKILL_SD})")
    ax.legend(title="Tier")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "00_skill_distribution.png", dpi=160)
    plt.close()


# ======================================================================
# 6. Main
# ======================================================================
def main() -> None:
    sns.set_style("whitegrid")
    rng = np.random.default_rng(RNG_SEED)

    print(f"[1/4] Generating {N_PLAYERS} players...")
    players = make_player_pool(N_PLAYERS, rng)
    print(players.groupby("tier").size().reindex(TIER_NAMES, fill_value=0)
          .to_string())

    print(f"\n[2/4] Simulating {N_ROUNDS} rounds of matchmaking under each mode...")
    G_sbmm   = simulate(players, "sbmm",   rng)
    G_random = simulate(players, "random", rng)
    print(f"   SBMM   graph: {G_sbmm.number_of_nodes()} nodes, "
          f"{G_sbmm.number_of_edges()} edges")
    print(f"   Random graph: {G_random.number_of_nodes()} nodes, "
          f"{G_random.number_of_edges()} edges")

    print("\n[3/4] Computing network metrics (this can take ~10s)...")
    m_sbmm   = network_metrics(G_sbmm)
    m_random = network_metrics(G_random)

    print("\n[4/4] Generating visualizations -> ./output/")
    plot_skill_distribution(players)
    plot_networks(G_sbmm, G_random)
    plot_degree_distribution(m_sbmm, m_random)
    summary_df = plot_metric_comparison(m_sbmm, m_random)
    plot_betweenness_vs_skill(G_sbmm, G_random, m_sbmm, m_random)
    plot_community_vs_tier(G_sbmm, m_sbmm, G_random, m_random)

    summary_df.to_csv(OUTPUT_DIR / "metrics_summary.csv", index=False)

    print("\nDone.\n")
    print("Metric summary")
    print("--------------")
    print(summary_df.to_string(index=False))
    print(f"\nFigures and CSV saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
