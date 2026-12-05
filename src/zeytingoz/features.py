"""Görüntü ön işleme ve dondurulmuş omurga: embedding çıkarma ile tahminin ORTAK kodu.

`scripts/extract_embeddings.py` (eğitim verisi) ve `zeytingoz.inference` (uygulama,
API) aynı fonksiyonları kullanır. Ön işlemede en küçük fark (ör. bilinear yerine
bicubic, kırpma, EXIF'in unutulması) uygulamaya gelen görüntünün embedding'ini
eğitim dağılımından kaydırır ve model sessizce kötüleşir. Bu yüzden ön işleme
yalnızca burada tanımlıdır.

Adımlar: EXIF yön düzeltme -> RGB -> 224x224 bicubic (kırpmadan) -> ImageNet normalizasyonu.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Union

import numpy as np
import timm
import torch
from PIL import Image, ImageOps
from torchvision import transforms

from . import config

ImageSource = Union[str, Path, bytes, BinaryIO, Image.Image]


def load_image(source: ImageSource) -> Image.Image:
    """Görüntüyü açar, EXIF yönünü uygular ve RGB'ye çevirir.

    Kabul edilenler: dosya yolu, bayt dizisi, dosya benzeri nesne veya PIL görüntüsü.
    Dönen görüntü belleğe tamamen yüklenmiştir (dosya kapatılabilir).
    Açılamayan / bozuk dosyada PIL'in hatası (UnidentifiedImageError, OSError) yükselir.
    """
    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source).convert("RGB")
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    with Image.open(source) as im:
        # convert() pikselleri okur; kesik (truncated) dosyalar burada hata verir.
        return ImageOps.exif_transpose(im).convert("RGB")  # telefon fotoğraflarının yönünü düzelt


def build_transform() -> transforms.Compose:
    # Kırpma yok: yaprağın kenarındaki lekeler kaybolmasın diye tüm görüntü 224x224'e ölçeklenir.
    return transforms.Compose(
        [
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ]
    )


def preprocess(source: ImageSource, transform: transforms.Compose | None = None) -> torch.Tensor:
    """Tek görüntü -> (3, 224, 224) normalize tensör."""
    return (transform or build_transform())(load_image(source))


def download_backbone_weights() -> dict[str, torch.Tensor]:
    """Sabit URL'deki ImageNet ağırlıklarını indirir (torch hub önbelleğinden okur)."""
    return torch.hub.load_state_dict_from_url(config.BACKBONE_WEIGHTS_URL, map_location="cpu", progress=True)


def create_backbone(state_dict: dict[str, torch.Tensor] | None = None, device: str | torch.device = "cpu") -> torch.nn.Module:
    """Sınıflandırıcısı kaldırılmış EfficientNet-B0 (çıktı: 1280 boyutlu global havuzlama).

    state_dict verilmezse ağırlıklar indirilir. Dönen model eval modundadır.
    """
    model = timm.create_model(config.BACKBONE, pretrained=False)
    model.load_state_dict(state_dict if state_dict is not None else download_backbone_weights(), strict=True)
    model.reset_classifier(0)  # sınıflandırıcıyı kaldır -> global pooling çıktısı (1280)
    return model.eval().to(device)


@torch.inference_mode()
def embed_batch(model: torch.nn.Module, batch: torch.Tensor) -> np.ndarray:
    """(B, 3, 224, 224) tensör -> (B, 1280) float32 embedding."""
    device = next(model.parameters()).device
    return model(batch.to(device)).float().cpu().numpy()
