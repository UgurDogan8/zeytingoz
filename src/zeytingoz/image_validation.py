"""Yüklenen görüntü baytlarının ortak doğrulaması (Streamlit ve FastAPI aynı fonksiyonu çağırır).

Görüntü ekrana ya da modele verilmeden ÖNCE:
1. Boş dosya reddedilir.
2. PIL başlığı okur; biçim JPEG, PNG, WEBP veya BMP olmalı (uzantıya değil içeriğe bakılır).
3. Piksel sayısı, pikseller çözülmeden başlıktan denetlenir (varsayılan sınır 40 megapiksel).
4. `verify()` dosya yapısını denetler. `verify()` sonrası görüntü kullanılamadığı için dosya
   yeniden açılır ve `load()` ile bütün pikseller çözülür; yarısı kesilmiş dosya burada yakalanır.

PIL'in hataları (UnidentifiedImageError, OSError, DecompressionBombError, ValueError, SyntaxError)
tek bir `InvalidImage` hatasına çevrilir; `reason` hatanın türünü, `message` kullanıcı metnini taşır.
"""
from __future__ import annotations

import io
import warnings
from dataclasses import dataclass

from PIL import Image, UnidentifiedImageError

MAX_IMAGE_PIXELS = 40_000_000
ALLOWED_FORMATS = {"JPEG": "JPG", "MPO": "JPG", "PNG": "PNG", "WEBP": "WEBP", "BMP": "BMP"}
INVALID_IMAGE_MESSAGE = "Dosya okunamadı. Geçerli bir fotoğraf (JPG, PNG, WEBP, BMP) yükleyin."

REASONS = {
    "empty": "Dosya boş.",
    "not_image": "Dosya bir görüntü olarak tanınmadı.",
    "unsupported_format": "Görüntü biçimi desteklenmiyor.",
    "too_large": "Görüntünün çözünürlüğü çok yüksek.",
    "corrupt": "Görüntü bozuk ya da yarıda kesilmiş.",
}


class InvalidImage(ValueError):
    """Bayt dizisi geçerli, desteklenen ve makul boyutlu bir görüntü değil."""

    def __init__(self, reason: str, detail: str | None = None) -> None:
        if reason not in REASONS:
            raise ValueError(f"Bilinmeyen neden: {reason}")
        self.reason = reason
        self.detail = detail or REASONS[reason]
        self.message = INVALID_IMAGE_MESSAGE
        super().__init__(f"{self.message} ({self.detail})")


@dataclass(frozen=True)
class ImageInfo:
    format: str
    width: int
    height: int

    @property
    def megapixels(self) -> float:
        return self.width * self.height / 1e6


def validate_image_bytes(data: bytes, max_pixels: int | None = None) -> ImageInfo:
    """Baytları doğrular; geçerliyse biçim ve boyutu döner, değilse InvalidImage yükseltir.

    max_pixels verilmezse modül düzeyindeki MAX_IMAGE_PIXELS (çağrı anındaki değer) kullanılır.
    """
    max_pixels = MAX_IMAGE_PIXELS if max_pixels is None else max_pixels
    if not data:
        raise InvalidImage("empty")
    try:
        with warnings.catch_warnings():
            # PIL'in sıkıştırma bombası uyarısı da hata sayılır.
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as im:
                fmt, (width, height) = im.format, im.size
                if fmt not in ALLOWED_FORMATS:
                    raise InvalidImage("unsupported_format", f"Görüntü biçimi desteklenmiyor ({fmt}).")
                if width * height > max_pixels:
                    raise InvalidImage(
                        "too_large",
                        f"Görüntü {width} × {height} piksel ({width * height / 1e6:.0f} MP); "
                        f"en fazla {max_pixels / 1e6:.0f} MP.",
                    )
                im.verify()
            with Image.open(io.BytesIO(data)) as im:
                im.load()
    except InvalidImage:
        raise
    except UnidentifiedImageError as exc:
        raise InvalidImage("not_image") from exc
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InvalidImage("too_large") from exc
    except (OSError, ValueError, SyntaxError) as exc:  # kesik dosya, bozuk başlık, hatalı parça
        raise InvalidImage("corrupt") from exc
    return ImageInfo(ALLOWED_FORMATS[fmt], width, height)
