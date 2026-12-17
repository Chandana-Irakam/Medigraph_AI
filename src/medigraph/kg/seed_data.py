"""Seed knowledge graph (three layers after Jiang et al. 2017): disease - symptom / finding / risk factor.

IMPORTANT FOR THE PAPER: the clinical content below is a conservative, textbook-level seed written
from the sources listed in SOURCES. Before submission, have a clinician (or your guide) review every
edge, and extend it from the cited guidelines. Frequencies are qualitative on purpose
(very_common / common / occasional / uncommon) -- do not quote them as measured percentages.
"""

DISEASES = {
    "Normal": "No acute cardiopulmonary abnormality",
    "Tuberculosis": "Pulmonary tuberculosis (Mycobacterium tuberculosis)",
    "Pneumonia": "Community-acquired pneumonia (bacterial / viral, non-COVID)",
    "COVID-19": "SARS-CoV-2 pneumonia",
}

SYMPTOMS = ["Persistent cough (>2 weeks)", "Productive cough / sputum", "Fever", "Night sweats", "Weight loss",
            "Haemoptysis", "Dyspnoea", "Pleuritic chest pain", "Fatigue", "Loss of smell or taste", "Myalgia"]

FINDINGS = ["Upper-lobe cavitation", "Upper-zone fibronodular opacities", "Miliary pattern",
            "Hilar / mediastinal lymphadenopathy", "Pleural effusion", "Lobar consolidation",
            "Air bronchograms", "Bilateral peripheral lower-zone opacities"]

RISK_FACTORS = ["HIV infection", "Diabetes mellitus", "Malnutrition", "Tobacco smoking", "Advanced age",
                "Chronic lung disease", "Close contact with infectious TB case", "Immunosuppression"]

# (disease, symptom, frequency)
PRESENTS_WITH = [
    ("Tuberculosis", "Persistent cough (>2 weeks)", "very_common"),
    ("Tuberculosis", "Night sweats", "common"),
    ("Tuberculosis", "Weight loss", "common"),
    ("Tuberculosis", "Fever", "common"),
    ("Tuberculosis", "Haemoptysis", "occasional"),
    ("Tuberculosis", "Fatigue", "common"),
    ("Pneumonia", "Productive cough / sputum", "very_common"),
    ("Pneumonia", "Fever", "very_common"),
    ("Pneumonia", "Dyspnoea", "common"),
    ("Pneumonia", "Pleuritic chest pain", "common"),
    ("Pneumonia", "Fatigue", "common"),
    ("COVID-19", "Fever", "very_common"),
    ("COVID-19", "Persistent cough (>2 weeks)", "uncommon"),
    ("COVID-19", "Dyspnoea", "common"),
    ("COVID-19", "Loss of smell or taste", "common"),
    ("COVID-19", "Fatigue", "very_common"),
    ("COVID-19", "Myalgia", "common"),
]

# (disease, finding, typicality)
SHOWS_FINDING = [
    ("Tuberculosis", "Upper-lobe cavitation", "typical"),
    ("Tuberculosis", "Upper-zone fibronodular opacities", "typical"),
    ("Tuberculosis", "Miliary pattern", "characteristic_but_uncommon"),
    ("Tuberculosis", "Hilar / mediastinal lymphadenopathy", "occasional"),
    ("Tuberculosis", "Pleural effusion", "occasional"),
    ("Pneumonia", "Lobar consolidation", "typical"),
    ("Pneumonia", "Air bronchograms", "typical"),
    ("Pneumonia", "Pleural effusion", "occasional"),
    ("COVID-19", "Bilateral peripheral lower-zone opacities", "typical"),
]

# (disease, risk factor)
RISK = [
    ("Tuberculosis", "HIV infection"), ("Tuberculosis", "Diabetes mellitus"), ("Tuberculosis", "Malnutrition"),
    ("Tuberculosis", "Tobacco smoking"), ("Tuberculosis", "Close contact with infectious TB case"),
    ("Tuberculosis", "Immunosuppression"),
    ("Pneumonia", "Advanced age"), ("Pneumonia", "Chronic lung disease"), ("Pneumonia", "Tobacco smoking"),
    ("Pneumonia", "Immunosuppression"),
    ("COVID-19", "Advanced age"), ("COVID-19", "Diabetes mellitus"), ("COVID-19", "Chronic lung disease"),
]

# (disease A, disease B, distinguishing feature)
DIFFERENTIAL = [
    ("Tuberculosis", "Pneumonia", "TB favours upper-zone cavitation and a subacute course with weight loss and night sweats; bacterial pneumonia favours lobar consolidation with an acute febrile illness."),
    ("COVID-19", "Pneumonia", "COVID-19 typically shows bilateral peripheral lower-zone opacities with anosmia/ageusia; bacterial pneumonia is more often unilateral lobar with purulent sputum."),
    ("Tuberculosis", "COVID-19", "TB: chronic cough, weight loss, upper-lobe disease; COVID-19: acute onset, bilateral peripheral lower-zone opacities. Confirm with microbiology / RT-PCR."),
]

# Next-step wording is deliberately generic and guideline-referenced; the LLM may only repeat it.
NEXT_STEPS = {
    "Tuberculosis": "Confirm with microbiological testing (sputum Xpert MTB/RIF or culture) per WHO diagnostic guidance; consider isolation per local policy.",
    "Pneumonia": "Clinical assessment of severity and sputum/blood work-up as indicated; treatment decisions follow local pneumonia guidelines.",
    "COVID-19": "Confirm with SARS-CoV-2 RT-PCR or antigen test; manage per current WHO/local clinical guidance.",
    "Normal": "No radiographic abnormality detected by the model; correlate clinically and repeat imaging if symptoms persist.",
}

SOURCES = {
    "S1": "WHO. Global Tuberculosis Report (annual). World Health Organization.",
    "S2": "WHO. Consolidated guidelines on tuberculosis: Module 3 - Diagnosis. World Health Organization.",
    "S3": "Nachiappan AC et al. Pulmonary tuberculosis: role of radiology in diagnosis and management. RadioGraphics 2017;37(1):52-72.",
    "S4": "Metlay JP et al. Diagnosis and treatment of adults with community-acquired pneumonia (ATS/IDSA guideline). Am J Respir Crit Care Med 2019;200(7):e45-e67.",
    "S5": "Wong HYF et al. Frequency and distribution of chest radiographic findings in patients positive for COVID-19. Radiology 2020;296(2):E72-E78.",
    "S6": "WHO. Clinical management of COVID-19: living guideline. World Health Organization.",
    "S7": "Hansell DM et al. Fleischner Society: glossary of terms for thoracic imaging. Radiology 2008;246(3):697-722.",
    "S8": "Jiang Y et al. The research of clinical decision support system based on three-layer knowledge base model. Comput Math Methods Med 2017.",
}

# which sources support which disease (for citation in reports)
DISEASE_SOURCES = {"Tuberculosis": ["S1", "S2", "S3", "S7"], "Pneumonia": ["S4", "S7"],
                   "COVID-19": ["S5", "S6", "S7"], "Normal": ["S7"]}

SEED = dict(diseases=DISEASES, symptoms=SYMPTOMS, findings=FINDINGS, risk_factors=RISK_FACTORS,
            presents_with=PRESENTS_WITH, shows_finding=SHOWS_FINDING, risk=RISK, differential=DIFFERENTIAL,
            next_steps=NEXT_STEPS, disease_sources=DISEASE_SOURCES)


def counts():
    n_nodes = len(DISEASES) + len(SYMPTOMS) + len(FINDINGS) + len(RISK_FACTORS)
    n_rel = len(PRESENTS_WITH) + len(SHOWS_FINDING) + len(RISK) + len(DIFFERENTIAL)
    return dict(nodes=n_nodes, relationships=n_rel, diseases=len(DISEASES), symptoms=len(SYMPTOMS),
                findings=len(FINDINGS), risk_factors=len(RISK_FACTORS))
