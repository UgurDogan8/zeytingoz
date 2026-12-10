"""Model fabrikası: model adı + hiperparametreler -> scikit-learn Pipeline.

Her model StandardScaler ile başlayan bir Pipeline'dır. Böylece ölçekleyici (ve
HistGradientBoosting'deki PCA) her CV katında yalnızca o katın eğitim kısmına fit
edilir, veri sızıntısı olmaz. Ağaç tabanlı modeller ölçeklemeden etkilenmez; tek
tip olsun diye onlarda da var.

Olasılık kalibrasyonu (`calibration`) tek yerden, bu fabrikada çözülür:
- None (varsayılan): svm = ölçekleyici + SVC, 3 katlı gruplu sigmoid kalibrasyonla;
  diğerleri kendi predict_proba'sı.
- "none": kalibrasyon yok. svm'de SVC'nin predict_proba'sı olmadığı için olasılıklar
  softmax(decision_function) ile üretilir (DecisionSoftmax) - bunlar KALİBRE EDİLMEMİŞ skorlardır.
- "sigmoid" / "isotonic": tek bir CalibratedClassifierCV katmanı kullanır.
  SVM'de bu katman ölçekleyici ile SVC'yi birlikte sarar.
"""
from __future__ import annotations

import numpy as np
from pandas import isna
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config

MODEL_NAMES = ["logreg", "svm", "rf", "knn", "hgb", "mlp"]
CALIBRATION_METHODS = ["none", "sigmoid", "isotonic"]
SVM_CALIBRATION_SPLITS = 3
SVM_CALIBRATION_SEED = 42
HGB_MAX_ITER = 500
MLP_MAX_ITER = 500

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


class DecisionSoftmax(ClassifierMixin, BaseEstimator):
    """predict_proba'sı olmayan bir sınıflandırıcı için softmax(decision_function).

    Yalnızca "kalibrasyonsuz" karşılaştırma tabanı içindir: çıktılar olasılık gibi toplanır
    (toplam 1) ama KALİBRE EDİLMEMİŞTİR.
    """

    proba_source = "softmax(decision_function)"

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def decision_function(self, X):
        return self.estimator_.decision_function(X)

    def predict_proba(self, X):
        scores = np.asarray(self.decision_function(X), dtype=float)
        if scores.ndim == 1:
            scores = np.column_stack((-scores, scores))
        return softmax(scores, axis=1)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class GroupedSVMCalibration(CalibratedClassifierCV):
    """Her fit girdisi için yerel, grup güvenli kalibrasyon katları üretir."""

    def fit(self, X, y, sample_weight=None, *, groups=None):
        y = np.asarray(y)
        groups = np.asarray(groups)
        if (groups.shape != (len(y),) or isna(groups).any()
                or any(isinstance(g, str) and not g.strip() for g in groups)):
            raise ValueError("SVM kalibrasyonu için her örneğe geçerli bir group_id verilmeli.")
        classes = set(y)
        if len(classes) < 2 or any(len(set(groups[y == label])) < SVM_CALIBRATION_SPLITS for label in classes):
            raise ValueError("SVM kalibrasyonu için her sınıfta en az 3 farklı grup gerekli.")
        splitter = StratifiedGroupKFold(n_splits=SVM_CALIBRATION_SPLITS, shuffle=True,
                                      random_state=SVM_CALIBRATION_SEED)
        folds = list(splitter.split(X, y, groups))
        if any(set(groups[tr]) & set(groups[va]) or set(y[tr]) != classes or set(y[va]) != classes
               for tr, va in folds):
            raise ValueError("SVM için her sınıfı içeren, çakışmasız gruplu kalibrasyon katları üretilemedi.")

        supplied_cv = self.cv
        if not isinstance(supplied_cv, (int, np.integer)):
            supplied = list(supplied_cv)
            if len(supplied) != len(folds) or any(
                not np.array_equal(a, c) or not np.array_equal(b, d)
                for (a, b), (c, d) in zip(supplied, folds)
            ):
                raise ValueError("SVM kalibrasyon katları fit girdisinin 3 katlı gruplu CV'siyle eşleşmeli.")
        elif supplied_cv != SVM_CALIBRATION_SPLITS:
            raise ValueError("SVM kalibrasyonu 3 gruplu kat gerektirir.")
        self.cv = folds
        try:
            super().fit(X, y, sample_weight=sample_weight)
        finally:
            self.cv = supplied_cv
        self.calibration_folds_ = folds
        return self


def group_fit_params(model: Pipeline, groups) -> dict:
    """Grupları yalnızca gruplu SVM kalibrasyonu yapan Pipeline adımına geçirir."""
    return {"clf__groups": groups} if isinstance(model.named_steps["clf"], GroupedSVMCalibration) else {}


def build_model(
    name: str,
    params: dict | None = None,
    seed: int = config.SEED,
    n_jobs: int = -1,
    calibration: str | None = None,
    calibration_cv=3,
) -> Pipeline:
    """Model adı ve hiperparametrelerden eğitilmeye hazır bir Pipeline döndürür.

    n_jobs yalnızca kendi içinde paralel çalışabilen modellere (rf, knn) geçer.
    CV katları zaten paralel koşuyorsa 1 verin, yoksa işlemci aşırı yüklenir.
    calibration: None | "none" | "sigmoid" | "isotonic" (modül açıklamasına bakın).
    calibration_cv: kalibrasyon katları. SVM'de varsayılan 3 veya aynı gruplu katların
    yerel indeks listesi kullanılabilir. Fit çağrısı `clf__groups` almalıdır.
    """
    if calibration not in (None, *CALIBRATION_METHODS):
        raise ValueError(f"Bilinmeyen kalibrasyon: {calibration}. Seçenekler: {CALIBRATION_METHODS}")
    p = dict(params or {})
    steps: list = [("scaler", StandardScaler())]

    if name == "logreg":
        clf = LogisticRegression(max_iter=5000, random_state=seed, **p)
    elif name == "svm":
        if p.pop("probability", False):
            raise ValueError("SVC'nin dahili olasılık kalibrasyonu group_id kullanamaz.")
        clf = SVC(kernel="rbf", random_state=seed, **p)
        if calibration != "none":
            estimator = Pipeline([*steps, ("svc", clf)])
            calibrated = GroupedSVMCalibration(estimator, method=calibration or "sigmoid",
                                               cv=calibration_cv, ensemble=False)
            return Pipeline([("clf", calibrated)])
    elif name == "rf":
        clf = RandomForestClassifier(n_jobs=n_jobs, random_state=seed, **p)
    elif name == "knn":
        clf = KNeighborsClassifier(n_jobs=n_jobs, **p)
    elif name == "hgb":
        # 1280 boyutta ağaç kurmak yavaş (eğitim başına ~15 sn); PCA ile 8 kat hızlanıyor
        # ve skor düşmüyor. Bileşen sayısı da bir hiperparametre.
        steps.append(("pca", PCA(n_components=int(p.pop("pca_components", 128)), random_state=seed)))
        clf = HistGradientBoostingClassifier(
            max_iter=HGB_MAX_ITER, early_stopping=False, random_state=seed, **p
        )
    elif name == "mlp":
        if "hidden_layer_sizes" in p:
            p["hidden_layer_sizes"] = decode_hidden_layers(p["hidden_layer_sizes"])
        # Adam eğitim kaybı iyileşmezse durabilir. Ayrı bir validasyon alt kümesi kullanılmaz.
        clf = MLPClassifier(
            max_iter=MLP_MAX_ITER, early_stopping=False, n_iter_no_change=15, random_state=seed, **p
        )
    elif name == "dummy":
        clf = DummyClassifier(random_state=seed, **p)
    else:
        raise ValueError(f"Bilinmeyen model: {name}. Seçenekler: {MODEL_NAMES + ['dummy']}")

    if calibration in ("sigmoid", "isotonic"):
        clf = CalibratedClassifierCV(clf, method=calibration, cv=calibration_cv, ensemble=False)
    elif calibration == "none" and not hasattr(clf, "predict_proba"):
        clf = DecisionSoftmax(clf)

    steps.append(("clf", clf))
    return Pipeline(steps)
