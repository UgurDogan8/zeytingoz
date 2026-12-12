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
SVM_CALIBRATION_METHOD = "sigmoid"
SVM_CALIBRATION_ENSEMBLE = False

# Bilimsel varsayılanlar, kurulu sklearn sürümünün get_params() çıktısından türetilmez.
SCALER_DEFAULTS = {"with_mean": True, "with_std": True}
PCA_DEFAULTS = {"n_components": 128, "svd_solver": "auto", "whiten": False, "tol": 0.0,
                "iterated_power": "auto", "n_oversamples": 10, "power_iteration_normalizer": "auto"}
MODEL_DEFAULTS = {
    "logreg": {"C": 1.0, "class_weight": None, "dual": False, "fit_intercept": True,
               "intercept_scaling": 1, "l1_ratio": 0.0, "solver": "lbfgs", "tol": 1e-4, "warm_start": False},
    "svm": {"C": 1.0, "kernel": "rbf", "degree": 3, "gamma": "scale", "coef0": 0.0,
            "shrinking": True, "tol": 1e-3, "class_weight": None, "max_iter": -1,
            "decision_function_shape": "ovr", "break_ties": False},
    "rf": {"n_estimators": 100, "criterion": "gini", "max_depth": None, "min_samples_split": 2,
           "min_samples_leaf": 1, "min_weight_fraction_leaf": 0.0, "max_features": "sqrt",
           "max_leaf_nodes": None, "min_impurity_decrease": 0.0, "bootstrap": True, "oob_score": False,
           "warm_start": False, "class_weight": None, "ccp_alpha": 0.0, "max_samples": None,
           "monotonic_cst": None},
    "knn": {"n_neighbors": 5, "weights": "uniform", "algorithm": "auto", "leaf_size": 30,
            "p": 2, "metric": "minkowski", "metric_params": None},
    "hgb": {"loss": "log_loss", "learning_rate": 0.1, "max_leaf_nodes": 31, "max_depth": None,
            "min_samples_leaf": 20, "l2_regularization": 0.0, "max_features": 1.0, "max_bins": 255,
            "categorical_features": "from_dtype", "monotonic_cst": None, "interaction_cst": None,
            "warm_start": False, "early_stopping": False, "scoring": "loss", "validation_fraction": 0.1,
            "n_iter_no_change": 10, "tol": 1e-7, "class_weight": None},
    "mlp": {"hidden_layer_sizes": (100,), "activation": "relu", "solver": "adam", "alpha": 1e-4,
            "batch_size": "auto", "learning_rate": "constant", "learning_rate_init": 1e-3, "power_t": 0.5,
            "shuffle": True, "tol": 1e-4, "warm_start": False, "momentum": 0.9, "nesterovs_momentum": True,
            "early_stopping": False, "validation_fraction": 0.1, "beta_1": 0.9, "beta_2": 0.999,
            "epsilon": 1e-8, "n_iter_no_change": 15, "max_fun": 15000},
}


def model_defaults(name: str) -> dict:
    iteration_limits = {"logreg": 5000, "hgb": HGB_MAX_ITER, "mlp": MLP_MAX_ITER}
    defaults = MODEL_DEFAULTS[name].copy()
    if name in iteration_limits:
        defaults["max_iter"] = iteration_limits[name]
    return defaults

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
    calibration_cv=SVM_CALIBRATION_SPLITS,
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
    defaults = model_defaults(name) if name in MODEL_DEFAULTS else {}
    steps: list = [("scaler", StandardScaler(**SCALER_DEFAULTS))]

    if name == "logreg":
        # Eski çağıranlar penalty= ile farklı düzenlileştirme isteyebilir.
        if "penalty" in p:
            defaults.pop("l1_ratio")
        clf = LogisticRegression(max_iter=defaults.pop("max_iter"), random_state=seed, **(defaults | p))
    elif name == "svm":
        if p.pop("probability", False):
            raise ValueError("SVC'nin dahili olasılık kalibrasyonu group_id kullanamaz.")
        clf = SVC(kernel=defaults.pop("kernel"), random_state=seed, **(defaults | p))
        if calibration != "none":
            estimator = Pipeline([*steps, ("svc", clf)])
            calibrated = GroupedSVMCalibration(estimator, method=calibration or SVM_CALIBRATION_METHOD,
                                               cv=calibration_cv, ensemble=SVM_CALIBRATION_ENSEMBLE)
            return Pipeline([("clf", calibrated)])
    elif name == "rf":
        clf = RandomForestClassifier(n_jobs=n_jobs, random_state=seed, **(defaults | p))
    elif name == "knn":
        clf = KNeighborsClassifier(n_jobs=n_jobs, **(defaults | p))
    elif name == "hgb":
        # 1280 boyutta ağaç kurmak yavaş (eğitim başına ~15 sn); PCA ile 8 kat hızlanıyor
        # ve skor düşmüyor. Bileşen sayısı da bir hiperparametre.
        components = int(p.pop("pca_components", PCA_DEFAULTS["n_components"]))
        steps.append(("pca", PCA(random_state=seed, **(PCA_DEFAULTS | {"n_components": components}))))
        clf = HistGradientBoostingClassifier(max_iter=defaults.pop("max_iter"),
                                             early_stopping=defaults.pop("early_stopping"),
                                             random_state=seed, **(defaults | p))
    elif name == "mlp":
        if "hidden_layer_sizes" in p:
            p["hidden_layer_sizes"] = decode_hidden_layers(p["hidden_layer_sizes"])
        # Adam eğitim kaybı iyileşmezse durabilir. Ayrı bir validasyon alt kümesi kullanılmaz.
        clf = MLPClassifier(max_iter=defaults.pop("max_iter"), early_stopping=defaults.pop("early_stopping"),
                            n_iter_no_change=defaults.pop("n_iter_no_change"), random_state=seed, **(defaults | p))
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
