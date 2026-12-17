"""Inspect / draw / load the knowledge graph.
python scripts/build_kg.py                 # print stats + save figure results/kg.png
python scripts/build_kg.py --neo4j         # also load into Neo4j (docker: see docs/02_VSCODE_SETUP.md)
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from medigraph.kg.seed_data import SEED, counts, SOURCES
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, networkx as nx

ap = argparse.ArgumentParser(); ap.add_argument("--neo4j", action="store_true")
ap.add_argument("--uri", default="bolt://localhost:7687"); ap.add_argument("--user", default="neo4j")
ap.add_argument("--password", default="medigraph123"); a = ap.parse_args()
print(counts())
G = nx.Graph(); col = {}
for d in SEED["diseases"]: G.add_node(d); col[d] = "#d62728"
for n in SEED["symptoms"]: G.add_node(n); col[n] = "#1f77b4"
for n in SEED["findings"]: G.add_node(n); col[n] = "#2ca02c"
for n in SEED["risk_factors"]: G.add_node(n); col[n] = "#ff7f0e"
for d, s, _ in SEED["presents_with"] + SEED["shows_finding"]: G.add_edge(d, s)
for d, r in SEED["risk"]: G.add_edge(d, r)
for x, y, _ in SEED["differential"]: G.add_edge(x, y, style="dashed")
pos = nx.spring_layout(G, seed=3, k=0.9)
plt.figure(figsize=(15, 11)); nx.draw(G, pos, node_color=[col[n] for n in G], with_labels=True, font_size=7, node_size=700, edge_color="#bbbbbb")
plt.title("MediGraph-AI seed knowledge graph (red=disease, blue=symptom, green=finding, orange=risk factor)")
os.makedirs("results", exist_ok=True); plt.savefig("results/kg.png", dpi=170, bbox_inches="tight"); print("saved results/kg.png")
if a.neo4j:
    from medigraph.kg.store import Neo4jKG
    kg = Neo4jKG(a.uri, a.user, a.password); kg.build(); kg.close(); print("loaded into Neo4j")
