"""Model paketinden Grad-CAM ve isteğe bağlı örtme duyarlılığı."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from . import config
from .features import ImageSource, embed_batch, load_image, preprocess

if TYPE_CHECKING:
    from .inference import Predictor


class ExplanationUnavailable(ValueError):
    """Seçilen açıklama yöntemi bu tahmin için güvenle uygulanamıyor."""


@dataclass(frozen=True)
class Heatmap:
    values: np.ndarray
    overlay: Image.Image


_MLP_ACTIVATIONS = {
    "identity": lambda x: x,
    "logistic": torch.sigmoid,
    "tanh": torch.tanh,
    "relu": torch.relu,
}
_SCORE_TOLERANCE = {"atol": 1e-5, "rtol": 1e-4}


def _class_ids(pipeline) -> np.ndarray:
    classes = np.asarray(getattr(pipeline, "classes_", ()))
    expected = np.arange(len(config.CLASSES))
    if classes.dtype.kind not in "iu" or not np.array_equal(np.sort(classes), expected):
        raise ExplanationUnavailable("Modelin sınıf kimlikleri ZeytinGöz sınıflarıyla uyuşmuyor.")
    return classes


def _class_column(pipeline, label: str) -> int:
    classes = _class_ids(pipeline)
    if label not in config.CLASS_TO_ID:
        raise ExplanationUnavailable("Açıklama için geçerli bir sınıf gerekir.")
    return int(np.flatnonzero(classes == config.CLASS_TO_ID[label])[0])


def _gradcam_steps(pipeline: Pipeline) -> tuple[list, LogisticRegression | MLPClassifier]:
    if type(pipeline) is not Pipeline or not pipeline.steps:
        raise ExplanationUnavailable("Grad-CAM için desteklenen bir scikit-learn hattı gerekir.")
    classifier = pipeline.steps[-1][1]
    if type(classifier) not in (LogisticRegression, MLPClassifier):
        raise ExplanationUnavailable(f"{type(classifier).__name__} için Grad-CAM kullanılamıyor.")
    transforms = [step for _, step in pipeline.steps[:-1] if step is not None and step != "passthrough"]
    for step in transforms:
        if type(step) not in (StandardScaler, PCA):
            raise ExplanationUnavailable(f"Grad-CAM girdi dönüşümü desteklenmiyor: {type(step).__name__}.")
    for step in [*transforms, classifier]:
        check_is_fitted(step)
    if type(classifier) is MLPClassifier and (
        classifier.out_activation_ != "softmax" or classifier.activation not in _MLP_ACTIVATIONS
    ):
        raise ExplanationUnavailable("MLP aktivasyonları Grad-CAM için desteklenmiyor.")
    _class_ids(pipeline)
    return transforms, classifier


def supports_gradcam(pipeline: Pipeline) -> bool:
    """Paketin eğitilmiş başlığı ve dönüşümleri Grad-CAM ile uyumlu mu?"""
    try:
        _gradcam_steps(pipeline)
    except (ExplanationUnavailable, NotFittedError):
        return False
    return True


def _project(x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    dtype = torch.promote_types(x.dtype, matrix.dtype)
    return x.to(dtype) @ matrix.to(dtype)


def pipeline_logits(pipeline: Pipeline, embedding: torch.Tensor) -> torch.Tensor:
    """Yerel scaler, PCA ve sınıflandırıcı skorlarını classes_ sırasıyla hesaplar."""
    transforms, classifier = _gradcam_steps(pipeline)
    return _pipeline_logits(transforms, classifier, embedding)


def _pipeline_logits(transforms, classifier, embedding: torch.Tensor) -> torch.Tensor:
    x = embedding

    def tensor(value) -> torch.Tensor:
        return torch.as_tensor(value, device=x.device)

    for step in transforms:
        if type(step) is StandardScaler:
            # scikit-learn merkezleme ve ölçeklemeyi girdi tipinde saklar.
            if step.with_mean:
                x = (x - tensor(step.mean_)).to(x.dtype)
            if step.with_std:
                x = (x / tensor(step.scale_)).to(x.dtype)
        else:
            components = tensor(step.components_.T)
            projected = _project(x, components)
            center = _project(tensor(step.mean_)[None, :], components)
            x = (projected - center).to(projected.dtype)
            if step.whiten:
                scale = np.sqrt(step.explained_variance_)
                scale = np.maximum(scale, np.finfo(scale.dtype).eps)
                x = (x / tensor(scale)).to(x.dtype)

    if type(classifier) is LogisticRegression:
        return _project(x, tensor(classifier.coef_.T)) + tensor(classifier.intercept_)

    activate = _MLP_ACTIVATIONS[classifier.activation]
    for weights, bias in zip(classifier.coefs_[:-1], classifier.intercepts_[:-1], strict=True):
        projected = _project(x, tensor(weights))
        x = activate((projected + tensor(bias)).to(projected.dtype))
    projected = _project(x, tensor(classifier.coefs_[-1]))
    return (projected + tensor(classifier.intercepts_[-1])).to(projected.dtype)


def _same_scores(actual: np.ndarray, expected: np.ndarray) -> bool:
    return (actual.shape == expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all()
            and np.allclose(actual, expected, **_SCORE_TOLERANCE))


def _check_score_parity(pipeline: Pipeline, embedding: torch.Tensor, logits: torch.Tensor) -> None:
    # Tek omurga geçişinin çıktısını üretimdeki scikit-learn hattına da ver.
    with torch.no_grad():
        x = embedding.detach().cpu().numpy()
        if not np.isfinite(x).all() or not torch.isfinite(logits).all():
            raise ExplanationUnavailable("Omurga çıktısı ve sınıf skorları sonlu olmalı.")
        if type(pipeline.steps[-1][1]) is LogisticRegression:
            if not _same_scores(logits.detach().cpu().numpy(), pipeline.decision_function(x.copy())):
                raise ExplanationUnavailable("Grad-CAM karar skorları modelle uyuşmuyor.")
        actual = logits.softmax(dim=1).detach().cpu().numpy()
        expected = pipeline.predict_proba(x.copy())
        if not _same_scores(actual, expected) or not np.array_equal(actual.argmax(1), expected.argmax(1)):
            raise ExplanationUnavailable("Grad-CAM sınıf olasılıkları modelle uyuşmuyor.")


def normalize_heatmap(values: np.ndarray) -> np.ndarray:
    """Pozitif katkıları [0, 1] aralığına ölçekler. Boş katkı haritası sıfır kalır."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ExplanationUnavailable("Isı haritası iki boyutlu, boş olmayan ve sonlu olmalı.")
    values = np.maximum(values, 0)
    peak = values.max()
    return values / peak if peak > 0 else values


def overlay_heatmap(image: Image.Image, values: np.ndarray, *, alpha: float = 0.55) -> Heatmap:
    """Isı haritasını EXIF yönü düzeltilmiş görüntü boyutuna getirir ve bindirir."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("Isı haritası saydamlığı [0, 1] aralığında olmalı.")
    image = load_image(image)
    heatmap = Image.fromarray(normalize_heatmap(values)).resize(image.size, Image.Resampling.BILINEAR)
    heatmap = np.asarray(heatmap).clip(0, 1)
    mask = Image.fromarray(np.rint(255 * alpha * heatmap).astype(np.uint8))
    color = Image.new("RGB", image.size, (255, 64, 16))
    return Heatmap(heatmap, Image.composite(color, image, mask))


def explain_gradcam(
    predictor: Predictor, source: ImageSource, *, label: str, is_ood: bool | None,
) -> Heatmap | None:
    """Açıkça ID kabul edilen görüntüde seçili sınıfın ham skoru için Grad-CAM."""
    if is_ood is not False:
        return None
    pipeline, backbone = predictor.pipeline, predictor.backbone
    try:
        # Önce destek denetimi, sonra görüntü ve omurga işlemleri.
        transforms, classifier = _gradcam_steps(pipeline)
        column = _class_column(pipeline, label)
        if backbone.training or not all(callable(getattr(backbone, name, None)) for name in (
            "forward_features", "forward_head",
        )):
            raise ExplanationUnavailable("Grad-CAM için eval modunda bir EfficientNet omurgası gerekir.")
        with torch.inference_mode(False), torch.enable_grad():
            image = load_image(source)
            batch = preprocess(image).unsqueeze(0).to(next(backbone.parameters()).device)
            # Hedef, final konvolüsyon bloğunun bn2/SiLU sonrası uzamsal çıkışıdır.
            # Bu tensörden önceki katmanların gradyanları haritanın hesabına girmez.
            with torch.no_grad():
                features = backbone.forward_features(batch)
            if features.ndim != 4 or not torch.isfinite(features).all():
                raise ExplanationUnavailable("Omurga sonlu ve uzamsal aktivasyonlar üretmeli.")
            features.requires_grad_(True)
            embedding = backbone.forward_head(features).float()
            logits = _pipeline_logits(transforms, classifier, embedding)
            _check_score_parity(pipeline, embedding, logits)
            gradient, = torch.autograd.grad(logits[0, column], features)
            if not torch.isfinite(gradient).all():
                raise ExplanationUnavailable("Grad-CAM gradyanı sonlu olmalı.")
            weights = gradient.mean(dim=(-2, -1), keepdim=True)
            values = (weights * features).sum(dim=1).relu()[0].detach().cpu().numpy()
        return overlay_heatmap(image, values)
    except ExplanationUnavailable:
        raise
    except (ValueError, RuntimeError, AttributeError, TypeError) as exc:
        raise ExplanationUnavailable("Paketin Grad-CAM hesabı tamamlanamadı.") from exc


def explain_occlusion(
    predictor: Predictor, source: ImageSource, *, label: str, is_ood: bool | None,
) -> Heatmap | None:
    """4×4 örtme duyarlılığı. Her hücre için hedef sınıf olasılığındaki düşüşü ölçer."""
    if is_ood is not False:
        return None
    pipeline = predictor.pipeline
    column = _class_column(pipeline, label)
    image = load_image(source)
    batch = preprocess(image).unsqueeze(0)
    original_score = pipeline.predict_proba(embed_batch(predictor.backbone, batch))[0, column]
    rows = np.linspace(0, batch.shape[-2], 5, dtype=int)
    cols = np.linspace(0, batch.shape[-1], 5, dtype=int)
    drops = np.empty((4, 4), dtype=np.float32)
    for row in range(4):
        masked = batch.repeat(4, 1, 1, 1)
        for col in range(4):
            # Normalize uzayındaki sıfır, ImageNet kanal ortalamasına karşılık gelir.
            masked[col, :, rows[row]:rows[row + 1], cols[col]:cols[col + 1]] = 0
        masked_scores = pipeline.predict_proba(embed_batch(predictor.backbone, masked))[:, column]
        drops[row] = original_score - masked_scores
    return overlay_heatmap(image, drops)
