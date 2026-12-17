"""Knowledge-graph access. Same interface for Neo4j (production) and an in-memory graph (no install needed)."""
from __future__ import annotations
from .seed_data import SEED, SOURCES


class InMemoryKG:
    backend = "in-memory"

    def __init__(self, seed=SEED):
        self.s = seed

    def disease_facts(self, disease: str) -> dict:
        s = self.s
        return dict(
            disease=disease, description=s["diseases"].get(disease, ""),
            symptoms=[dict(name=a, frequency=f) for d, a, f in s["presents_with"] if d == disease],
            findings=[dict(name=a, typicality=t) for d, a, t in s["shows_finding"] if d == disease],
            risk_factors=[a for d, a in s["risk"] if d == disease],
            differentials=[dict(other=(b if a == disease else a), feature=x) for a, b, x in s["differential"] if disease in (a, b)],
            next_step=s["next_steps"].get(disease, ""),
            sources=[dict(id=i, text=SOURCES[i]) for i in s["disease_sources"].get(disease, [])])

    def close(self):
        pass


class Neo4jKG:
    """Same API, backed by Neo4j. Build it once with `python scripts/build_kg.py --neo4j`."""
    backend = "neo4j"

    def __init__(self, uri="bolt://localhost:7687", user="neo4j", password="medigraph123"):
        from neo4j import GraphDatabase
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.driver.verify_connectivity()
        self._mem = InMemoryKG()    # for static text (next steps / sources)

    def _run(self, q, **kw):
        with self.driver.session() as ses:
            return [r.data() for r in ses.run(q, **kw)]

    def disease_facts(self, disease):
        sym = self._run("MATCH (:Disease {name:$d})-[r:PRESENTS_WITH]->(s:Symptom) RETURN s.name AS name, r.frequency AS frequency", d=disease)
        fin = self._run("MATCH (:Disease {name:$d})-[r:SHOWS_FINDING]->(f:Finding) RETURN f.name AS name, r.typicality AS typicality", d=disease)
        rsk = [r["name"] for r in self._run("MATCH (:Disease {name:$d})-[:ASSOCIATED_WITH_RISK]->(x:RiskFactor) RETURN x.name AS name", d=disease)]
        dif = self._run("MATCH (a:Disease)-[r:DIFFERENTIAL_OF]-(b:Disease {name:$d}) RETURN a.name AS other, r.feature AS feature", d=disease)
        base = self._mem.disease_facts(disease)
        base.update(symptoms=sym, findings=fin, risk_factors=rsk, differentials=dif)
        return base

    def build(self, wipe=True):
        s = SEED
        with self.driver.session() as ses:
            if wipe:
                ses.run("MATCH (n) DETACH DELETE n")
            for d, desc in s["diseases"].items():
                ses.run("MERGE (x:Disease {name:$n}) SET x.description=$d", n=d, d=desc)
            for lbl, items in [("Symptom", s["symptoms"]), ("Finding", s["findings"]), ("RiskFactor", s["risk_factors"])]:
                for n in items:
                    ses.run(f"MERGE (:{lbl} {{name:$n}})", n=n)
            for d, a, f in s["presents_with"]:
                ses.run("MATCH (d:Disease {name:$d}),(a:Symptom {name:$a}) MERGE (d)-[:PRESENTS_WITH {frequency:$f}]->(a)", d=d, a=a, f=f)
            for d, a, t in s["shows_finding"]:
                ses.run("MATCH (d:Disease {name:$d}),(a:Finding {name:$a}) MERGE (d)-[:SHOWS_FINDING {typicality:$t}]->(a)", d=d, a=a, t=t)
            for d, a in s["risk"]:
                ses.run("MATCH (d:Disease {name:$d}),(a:RiskFactor {name:$a}) MERGE (d)-[:ASSOCIATED_WITH_RISK]->(a)", d=d, a=a)
            for a, b, x in s["differential"]:
                ses.run("MATCH (a:Disease {name:$a}),(b:Disease {name:$b}) MERGE (a)-[:DIFFERENTIAL_OF {feature:$x}]->(b)", a=a, b=b, x=x)

    def close(self):
        self.driver.close()


def get_kg(prefer_neo4j=False, **kw):
    """Neo4j if requested and reachable, otherwise the in-memory graph (identical content)."""
    if prefer_neo4j:
        try:
            return Neo4jKG(**kw)
        except Exception as e:
            print(f"[kg] Neo4j unavailable ({type(e).__name__}); using in-memory KG")
    return InMemoryKG()
