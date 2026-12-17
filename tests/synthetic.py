"""Tiny synthetic stand-ins for the five datasets (same folder layouts) so the WHOLE pipeline can be
smoke-tested on a laptop CPU in ~2 minutes without downloading anything."""
import os, cv2, numpy as np, pandas as pd


def fake_xray(label, seed, size=300):
    r = np.random.RandomState(seed)
    g = np.full((size, size), 35, np.uint8)
    cv2.ellipse(g, (100, 150), (48, 100), 0, 0, 360, 110, -1)
    cv2.ellipse(g, (200, 150), (48, 100), 0, 0, 360, 110, -1)
    lungs = np.zeros_like(g); cv2.ellipse(lungs, (100, 150), (48, 100), 0, 0, 360, 255, -1); cv2.ellipse(lungs, (200, 150), (48, 100), 0, 0, 360, 255, -1)
    if label == "Tuberculosis":
        cv2.circle(g, (95, 85), 22, 220, -1)
    elif label == "Pneumonia":
        cv2.circle(g, (205, 215), 28, 215, -1)
    elif label == "COVID-19":
        for _ in range(8):
            cv2.circle(g, (int(r.choice([65, 235])), int(r.randint(100, 220))), 10, 200, -1)
    cv2.rectangle(g, (3, 3), (50, 30), 255, -1)             # marker outside lungs
    g = np.clip(g.astype(int) + r.randint(0, 12, g.shape) - 6, 0, 255).astype(np.uint8)
    return g, lungs


def make_all(root, n=24, seed=0):
    s = seed
    def w(path, img):
        os.makedirs(os.path.dirname(path), exist_ok=True); cv2.imwrite(path, img)
    roots = {}
    cr = os.path.join(root, "COVID-19_Radiography_Dataset"); roots["covid_radiography"] = cr
    for cls, folder in [("COVID-19", "COVID"), ("Normal", "Normal"), ("Pneumonia", "Viral Pneumonia")]:
        for i in range(n):
            s += 1; g, l = fake_xray(cls, s)
            w(f"{cr}/{folder}/images/{folder}-{i}.png", g); w(f"{cr}/{folder}/masks/{folder}-{i}.png", l)
    ke = os.path.join(root, "chest_xray"); roots["kermany"] = ke
    for cls, folder in [("Normal", "NORMAL"), ("Pneumonia", "PNEUMONIA")]:
        for i in range(n):
            s += 1; g, _ = fake_xray(cls, s)
            name = f"IM-{i:04d}-0001.jpeg" if cls == "Normal" else f"person{i}_bacteria_{i}.jpeg"
            w(f"{ke}/train/{folder}/{name}", g)
    # a duplicate of a COVID-Rad Normal image placed inside Kermany (real-world situation!)
    dup = cv2.imread(f"{cr}/Normal/images/Normal-0.png", 0); w(f"{ke}/test/NORMAL/IM-9999-0001.jpeg", dup)
    sz = os.path.join(root, "shenzhen"); roots["shenzhen"] = sz
    for i in range(n):
        for lab in (0, 1):
            s += 1; g, _ = fake_xray("Tuberculosis" if lab else "Normal", s)
            w(f"{sz}/CXR_png/CHNCXR_{i + 1 + lab * 1000:04d}_{lab}.png", g)
    tb = os.path.join(root, "TBX11K"); roots["tbx11k"] = tb
    for folder, cls in [("health", "Normal"), ("tb", "Tuberculosis"), ("sick", "Pneumonia")]:
        for i in range(n):
            s += 1; g, _ = fake_xray(cls, s); w(f"{tb}/imgs/{folder}/{folder[0]}{i:04d}.png", g)
    nih = os.path.join(root, "nih"); roots["nih"] = nih
    rows = []
    for i in range(2 * n):
        s += 1; cls = "Normal" if i % 2 == 0 else "Pneumonia"; g, _ = fake_xray(cls, s)
        fn = f"{i:08d}_000.png"; w(f"{nih}/images_001/images/{fn}", g)
        rows.append({"Image Index": fn, "Finding Labels": "No Finding" if cls == "Normal" else "Pneumonia|Edema", "Patient ID": i // 2})
    pd.DataFrame(rows).to_csv(f"{nih}/Data_Entry_2017.csv", index=False)
    return roots


def make_external(root, covid_rad_root=None, n=6, seed=10_000):
    """Synthetic Montgomery (with a mask folder that must be ignored) and Cohen collection (metadata.csv with
    a lateral view, a CT row and a planted duplicate of a COVID-19 Radiography image)."""
    s = seed
    def w(path, img):
        os.makedirs(os.path.dirname(path), exist_ok=True); cv2.imwrite(path, img)
    mc = os.path.join(root, "montgomery")
    for i in range(n):
        for lab in (0, 1):
            s += 1; g, l = fake_xray("Tuberculosis" if lab else "Normal", s)
            w(f"{mc}/images/MCUCXR_{i + 1 + lab * 100:04d}_{lab}.png", g)
            w(f"{mc}/masks/MCUCXR_{i + 1 + lab * 100:04d}_{lab}.png", l)
    co = os.path.join(root, "covid-chestxray-dataset")
    rows = []
    spec = [("Pneumonia/Viral/COVID-19", "COVID-19", "PA", "X-ray", "fever and dry cough, anosmia"),
            ("No Finding", "Normal", "PA", "X-ray", ""),
            ("Pneumonia/Bacterial/Streptococcus", "Pneumonia", "AP", "X-ray", "productive cough with sputum"),
            ("Tuberculosis", "Tuberculosis", "PA", "X-ray", "night sweats, weight loss")]
    for i in range(n):
        for finding, cls, view, mod, notes in spec:
            s += 1; g, _ = fake_xray(cls, s); fn = f"c{s}.png"
            w(f"{co}/images/{fn}", g)
            rows.append(dict(patientid=i, finding=finding, view=view, modality=mod, filename=fn, folder="images", clinical_notes=notes))
    s += 1; g, _ = fake_xray("COVID-19", s); w(f"{co}/images/lat.png", g)
    rows.append(dict(patientid=99, finding="Pneumonia/Viral/COVID-19", view="L", modality="X-ray", filename="lat.png", folder="images", clinical_notes=""))
    rows.append(dict(patientid=98, finding="Pneumonia/Viral/COVID-19", view="Axial", modality="CT", filename="ct.png", folder="images", clinical_notes=""))
    if covid_rad_root:                                       # Cohen images re-used by COVID-19 Radiography (real situation)
        dup = cv2.imread(f"{covid_rad_root}/COVID/images/COVID-0.png", 0); w(f"{co}/images/dup.png", dup)
        rows.append(dict(patientid=97, finding="Pneumonia/Viral/COVID-19", view="PA", modality="X-ray", filename="dup.png", folder="images", clinical_notes=""))
    pd.DataFrame(rows).to_csv(f"{co}/metadata.csv", index=False)
    return {"montgomery": mc, "cohen": co}
