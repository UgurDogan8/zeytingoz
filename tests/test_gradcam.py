"""İndirimsiz ve eğitimsiz Grad-CAM kontrolleri."""
import io

import numpy as np
import pytest
import torch
from PIL import Image
from scipy.special import expit, softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from zeytingoz import config
from zeytingoz.features import preprocess
from zeytingoz.gradcam import (
    ExplanationUnavailable,
    explain_gradcam,
    explain_occlusion,
    normalize_heatmap,
    overlay_heatmap,
    pipeline_logits,
)
from zeytingoz.inference import Predictor


def _logreg() -> LogisticRegression:
    classifier = LogisticRegression()
    classifier.n_features_in_ = 2
    classifier.classes_ = np.array([2, 0, 1])
    classifier.coef_ = np.array([[0., 1.], [1., 0.], [-1., -1.]])
    classifier.intercept_ = np.array([0.2, 0.1, -0.3])
    return classifier


class TinyBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_head = torch.nn.Conv2d(3, 2, 1, bias=False)
        with torch.no_grad():
            self.conv_head.weight.copy_(torch.eye(3)[:2, :, None, None])

    def forward_features(self, batch):
        return self.conv_head(torch.nn.functional.avg_pool2d(batch, 4))

    def forward_head(self, features):
        return features.mean(dim=(2, 3))

    def forward(self, batch):
        return self.forward_head(self.forward_features(batch))


@pytest.fixture
def predictor():
    # Yöntem seçimi paket etiketi yerine sınıflandırıcı nesnesini kullanmalı.
    pipeline = Pipeline([("clf", _logreg())])
    return Predictor(pipeline, TinyBackbone().eval().requires_grad_(False), "rf", {}, {})


@pytest.fixture
def image():
    pixels = np.full((8, 12, 3), 28, dtype=np.uint8)
    pixels[:, :6, 0] = 245  # kırmızı kanal solda yoğun
    pixels[:4, :, 1] = 245  # yeşil kanal üstte yoğun
    return Image.fromarray(pixels)


def _transforms(pca: bool, with_mean: bool, with_std: bool) -> list:
    scaler = StandardScaler(copy=False, with_mean=with_mean, with_std=with_std)
    scaler.n_features_in_ = 2
    scaler.mean_ = np.array([0.25, -0.5])
    scaler.scale_ = np.array([1.5, 0.7])
    steps = [("scaler", scaler)]
    if pca:
        reducer = PCA(n_components=2, whiten=True)
        reducer.n_features_in_ = 2
        reducer.mean_ = np.array([0.4, -0.1], dtype=np.float32)
        reducer.components_ = np.array([[0.6, 0.8], [-0.8, 0.6]], dtype=np.float32)
        reducer.explained_variance_ = np.array([4.0, 0.25], dtype=np.float32)
        steps.append(("pca", reducer))
    return steps


@pytest.mark.parametrize("pca,with_mean,with_std", [(False, True, True), (True, False, True), (True, True, False)])
def test_logreg_score_parity(pca, with_mean, with_std):
    pipeline = Pipeline([*_transforms(pca, with_mean, with_std), ("clf", _logreg())])
    x = np.array([[1., -0.3], [0.2, 1.5]], dtype=np.float32)
    logits = pipeline_logits(pipeline, torch.from_numpy(x)).detach().numpy()
    np.testing.assert_allclose(logits, pipeline.decision_function(x.copy()), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(softmax(logits, axis=1), pipeline.predict_proba(x.copy()), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("activation,activate", [
    ("identity", np.asarray), ("logistic", expit), ("tanh", np.tanh), ("relu", lambda x: np.maximum(x, 0)),
])
def test_mlp_score_parity(activation, activate):
    classifier = MLPClassifier(activation=activation)
    classifier.n_features_in_ = 2
    classifier.classes_ = np.arange(3)
    classifier.n_layers_ = 4
    classifier.n_outputs_ = 3
    classifier.out_activation_ = "softmax"
    classifier.coefs_ = [np.array(weights, dtype=np.float32) for weights in (
        [[1., -0.4], [-0.2, 0.8]], [[1.1, 0.7], [-0.1, 0.3]], [[1., 0.4, -0.8], [0.7, 1., -0.4]],
    )]
    classifier.intercepts_ = [np.array(bias, dtype=np.float32) for bias in (
        [0.3, 0.1], [-0.2, 0.4], [-0.2, 0, 0.3],
    )]
    pipeline = Pipeline([*_transforms(True, True, True), ("clf", classifier)])
    x = np.array([[1., -0.3], [0.2, 1.5]], dtype=np.float32)
    hidden = pipeline[:-1].transform(x.copy())
    for weights, bias in zip(classifier.coefs_[:-1], classifier.intercepts_[:-1], strict=True):
        hidden = activate(hidden @ weights + bias)
    expected = hidden @ classifier.coefs_[-1] + classifier.intercepts_[-1]

    inputs = torch.tensor(x, requires_grad=True)
    logits = pipeline_logits(pipeline, inputs)
    np.testing.assert_allclose(logits.detach().numpy(), expected, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(logits.softmax(1).detach().numpy(), pipeline.predict_proba(x.copy()),
                               rtol=1e-4, atol=1e-5)
    gradient, = torch.autograd.grad(logits[:, 0].sum(), inputs)
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0


def test_heatmap_class_order_dimensions_and_frozen_backbone(predictor, image, monkeypatch):
    monkeypatch.setattr(config, "IMG_SIZE", 8)
    with torch.inference_mode():
        red = explain_gradcam(predictor, image, label="healthy", is_ood=False)
        green = explain_gradcam(predictor, image, label="peacock_spot", is_ood=False)

    for result in (red, green):
        assert result.overlay.size == image.size
        assert result.overlay.mode == "RGB"
        assert result.values.shape == (image.height, image.width)
        assert np.isfinite(result.values).all()
        assert (result.values.min(), result.values.max()) == (0, 1)
    assert red.values[0, 0] > red.values[0, -1]
    assert red.values[0, 0] == red.values[-1, 0]
    assert green.values[0, 0] > green.values[-1, 0]
    assert green.values[0, 0] == green.values[0, -1]
    assert all(parameter.grad is None for parameter in predictor.backbone.parameters())


def test_invalid_class_ids_are_rejected(predictor):
    predictor.pipeline.named_steps["clf"].classes_ = np.array([2, 2, 1])
    with pytest.raises(ExplanationUnavailable, match="sınıf kimlikleri"):
        explain_gradcam(predictor, object(), label="healthy", is_ood=False)


def test_preprocessing_and_exif_match_production(predictor, image, monkeypatch):
    exif = Image.Exif()
    exif[0x0112] = 6
    encoded = io.BytesIO()
    image.convert("L").save(encoded, format="JPEG", exif=exif)
    data = encoded.getvalue()
    forward = predictor.backbone.forward_features
    received = []

    def capture(batch):
        received.append(batch.detach().clone())
        return forward(batch)

    monkeypatch.setattr(predictor.backbone, "forward_features", capture)
    result = explain_gradcam(predictor, io.BytesIO(data), label="healthy", is_ood=False)
    assert result.overlay.size == (image.height, image.width)
    assert len(received) == 1
    torch.testing.assert_close(received[0][0], preprocess(data), rtol=0, atol=0)


def test_runtime_probability_mismatch_blocks_heatmap(predictor, image, monkeypatch):
    monkeypatch.setattr(config, "IMG_SIZE", 8)
    monkeypatch.setattr(predictor.pipeline, "predict_proba", lambda x: np.full((len(x), 3), 1 / 3))
    with pytest.raises(ExplanationUnavailable, match="olasılıkları"):
        explain_gradcam(predictor, image, label="healthy", is_ood=False)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_invalid_heatmap_values_raise(invalid):
    with pytest.raises(ExplanationUnavailable, match="sonlu"):
        normalize_heatmap(np.array([[invalid]]))


def test_empty_positive_evidence_leaves_image_visible(image):
    result = overlay_heatmap(image, np.array([[-1., 0.]]))
    assert not result.values.any()
    np.testing.assert_array_equal(np.asarray(result.overlay), np.asarray(image))


def test_non_finite_gradient_is_rejected(predictor, image, monkeypatch):
    monkeypatch.setattr(config, "IMG_SIZE", 8)
    forward = predictor.backbone.forward_head

    def non_finite_gradient(features):
        features.register_hook(lambda gradient: torch.full_like(gradient, torch.inf))
        return forward(features)

    monkeypatch.setattr(predictor.backbone, "forward_head", non_finite_gradient)
    with pytest.raises(ExplanationUnavailable, match="gradyanı sonlu"):
        explain_gradcam(predictor, image, label="healthy", is_ood=False)


@pytest.mark.parametrize("explain", [explain_gradcam, explain_occlusion])
@pytest.mark.parametrize("is_ood", [True, None])
def test_ood_and_unknown_skip_all_explanation_work(explain, is_ood):
    assert explain(object(), object(), label="healthy", is_ood=is_ood) is None


@pytest.mark.parametrize("classifier", [
    RandomForestClassifier(), KNeighborsClassifier(), HistGradientBoostingClassifier(),
    CalibratedClassifierCV(LogisticRegression()),
])
def test_unsupported_classifier_is_rejected_before_backbone(predictor, classifier):
    predictor.pipeline = Pipeline([("clf", classifier)])
    with pytest.raises(ExplanationUnavailable, match=type(classifier).__name__):
        explain_gradcam(predictor, object(), label="healthy", is_ood=False)


def test_occlusion_measures_the_fixed_target_probability(predictor, image, monkeypatch):
    monkeypatch.setattr(config, "IMG_SIZE", 8)
    result = explain_occlusion(predictor, image, label="healthy", is_ood=False)
    assert result.overlay.size == image.size
    assert np.isfinite(result.values).all()
    assert result.values[:, 0].min() > result.values[:, -1].max()
