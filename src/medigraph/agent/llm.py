import json
import requests

SYSTEM = (
    "You are a clinical decision-support writer for chest X-ray results. You may ONLY use the numbered facts "
    "provided. Do not add any diagnosis, drug, dose, number or statement that is not in the facts. After every "
    "sentence put the supporting fact ids in square brackets, e.g. [F2,F5]. If facts are insufficient say so. "
    "Write exactly four sections titled: Impression, Evidence, Differentials, Next steps. Maximum 250 words. "
    "This is decision support; the clinician stays in charge."
)


class OllamaLLM:
    """Llama 3.1 8B served locally by Ollama (free).  `ollama pull llama3.1:8b`"""
    name = "ollama"

    def __init__(self, model="llama3.1:8b", host="http://localhost:11434", temperature=0.2, timeout=120, seed=None):
        self.model, self.host, self.temperature, self.timeout = model, host, temperature, timeout
        self.seed = seed      # fixed sampling seed makes an audit run repeatable (same model build + hardware)

    def available(self):
        try:
            return requests.get(self.host + "/api/tags", timeout=2).ok
        except Exception:
            return False

    def generate(self, facts: dict) -> str:
        fact_txt = "\n".join(f"{k}: {v}" for k, v in facts.items())
        r = requests.post(self.host + "/api/chat", timeout=self.timeout, json={
            "model": self.model, "stream": False,
            "options": {"temperature": self.temperature, **({} if self.seed is None else {"seed": self.seed})},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"FACTS:\n{fact_txt}\n\nWrite the report."}]})
        r.raise_for_status()
        return r.json()["message"]["content"].strip()
