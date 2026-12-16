"""Ortak görüntü doğrulaması: bozuk, kesik, boş, desteklenmeyen ve aşırı büyük dosyalar."""
from __future__ import annotations

import pytest

from conftest import encode_image
from zeytingoz import image_validation
from zeytingoz.image_validation import INVALID_IMAGE_MESSAGE, InvalidImage, validate_image_bytes


@pytest.mark.parametrize("case", ["text_as_jpg", "truncated_jpg", "empty"])
def test_invalid_uploads_are_rejected(invalid_uploads, case):
    _, data, reason = invalid_uploads[case]
    with pytest.raises(InvalidImage) as info:
        validate_image_bytes(data)
    assert info.value.reason == reason
    assert info.value.message == INVALID_IMAGE_MESSAGE
    assert isinstance(info.value, ValueError)


def test_truncated_jpeg_header_is_still_readable_but_rejected(jpeg_bytes):
    # Başlık sağlam olduğu için Image.open başarılı olur; hata ancak pikseller çözülürken çıkar.
    from io import BytesIO

    from PIL import Image

    cut = jpeg_bytes[: len(jpeg_bytes) // 2]
    with Image.open(BytesIO(cut)) as im:
        assert im.size == (160, 120)
    with pytest.raises(InvalidImage, match="yarıda kesilmiş"):
        validate_image_bytes(cut)


@pytest.mark.parametrize("fmt,expected", [("PNG", "PNG"), ("JPEG", "JPG"), ("WEBP", "WEBP"), ("BMP", "BMP")])
def test_supported_formats_pass(fmt, expected):
    info = validate_image_bytes(encode_image(fmt))
    assert (info.format, info.width, info.height) == (expected, 160, 120)


def test_unsupported_format_is_rejected():
    with pytest.raises(InvalidImage) as info:
        validate_image_bytes(encode_image("GIF"))
    assert info.value.reason == "unsupported_format"


def test_pixel_limit_checked_from_header(monkeypatch):
    data = encode_image("PNG", (200, 100))  # 20.000 piksel
    assert validate_image_bytes(data, max_pixels=20_000).width == 200
    with pytest.raises(InvalidImage) as info:
        validate_image_bytes(data, max_pixels=19_999)
    assert info.value.reason == "too_large"
    monkeypatch.setattr(image_validation, "MAX_IMAGE_PIXELS", 10_000)  # varsayılan çağrı anında okunur
    with pytest.raises(InvalidImage):
        validate_image_bytes(data)


def test_default_limit_is_40_megapixels():
    assert image_validation.MAX_IMAGE_PIXELS == 40_000_000
