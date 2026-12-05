"""Model fabrikası: model adı + hiperparametreler -> scikit-learn Pipeline.

Her model StandardScaler ile başlayan bir Pipeline'dır. Böylece ölçekleyici (ve
HistGradientBoosting'deki PCA) her CV katında yalnızca o katın eğitim kısmına fit
edilir, veri sızıntısı olmaz. Ağaç tabanlı modeller ölçeklemeden etkilenmez; tek
tip olsun diye onlarda da var.
"""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config

MODEL_NAMES = ["logreg", "svm", "rf", "knn", "hgb", "mlp"]

MODEL_LABELS = {
    "logreg": "Lojistik Regresyon",
    "svm": "SVM (RBF)",
    "rf": "Random Forest",
    "knn": "k-NN",
    "hgb": "HistGradientBoosting",
    "mlp": "MLP",
    "dummy": "Dummy (baseline)",
}


def decode_hidden_layers(value: str) -> tuple[int, ...]:
    """'256-128' -> (256, 128). Optuna kategorilerde tuple kabul etmediği için metin tutulur."""
    return tuple(int(v) for v in str(value).split("-"))


def build_model(name: str, params: dict | None = None, seed: int = config.SEED, n_jobs: int = -1) -> Pipeline:
    """Model adı ve hiperparametrelerden eğitilmeye hazır bir Pipeline döndürür.

    n_jobs yalnızca kendi içinde paralel çalışabilen modellere (rf, knn) geçer.
    CV katları zaten paralel koşuyorsa 1 verin, yoksa işlemci aşırı yüklenir.
    """
    p = dict(params or {})
    steps: list = [("scaler", StandardScaler())]

    if name == "logreg":
        clf = LogisticRegression(max_iter=5000, random_state=seed, **p)
    elif name == "svm":
        # SVC(probability=True) yeni scikit-learn'de kaldırılıyor; olasılıklar için
        # Platt (sigmoid) kalibrasyonu açıkça yapılır. Uygulamadaki güven skorları buradan gelir.
        clf = CalibratedClassifierCV(SVC(kernel="rbf", random_state=seed, **p), method="sigmoid", cv=3, ensemble=False)
    elif name == "rf":
        clf = RandomForestClassifier(n_jobs=n_jobs, random_state=seed, **p)
    elif name == "knn":
        clf = KNeighborsClassifier(n_jobs=n_jobs, **p)
    elif name == "hgb":
        # 1280 boyutta ağaç kurmak yavaş (eğitim başına ~15 sn); PCA ile 8 kat hızlanıyor
        # ve skor düşmüyor. Bileşen sayısı da bir hiperparametre.
        steps.append(("pca", PCA(n_components=int(p.pop("pca_components", 128)), random_state=seed)))
        clf = HistGradientBoostingClassifier(
            max_iter=500, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=seed, **p
        )
    elif name == "mlp":
        if "hidden_layer_sizes" in p:
            p["hidden_layer_sizes"] = decode_hidden_layers(p["hidden_layer_sizes"])
        clf = MLPClassifier(
            max_iter=500, early_stopping=True, validation_fraction=0.1, n_iter_no_change=15, random_state=seed, **p
        )
    elif name == "dummy":
        clf = DummyClassifier(random_state=seed, **p)
    else:
        raise ValueError(f"Bilinmeyen model: {name}. Seçenekler: {MODEL_NAMES + ['dummy']}")

    steps.append(("clf", clf))
    return Pipeline(steps)
