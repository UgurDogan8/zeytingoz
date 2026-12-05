import io

import numpy as np
import pytest
import torch
from PIL import Image, UnidentifiedImageError

from zeytingoz import config
from zeytingoz.features import build_transform, load_image, preprocess

PARITY_COS = 0.999  # farklı torch sürümleri yüzünden tam 1 çıkmayabilir


def _jpeg_bytes(img: Image.Image, **save_kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", **save_kw)
    return buf.getvalue()


def test_load_image_applies_exif_orientation():
    # 40x20 görüntü + EXIF Orientation=6 (90° döndür) -> açılınca 20x40 olmalı
    exif = Image.Exif()
    exif[0x0112] = 6
    data = _jpeg_bytes(Image.new("RGB", (40, 20), "white"), exif=exif)
    assert load_image(data).size == (20, 40)


def test_load_image_converts_to_rgb():
    assert load_image(Image.new("L", (10, 10))).mode == "RGB"
    assert load_image(Image.new("RGBA", (10, 10))).mode == "RGB"


def test_path_bytes_fileobj_and_pil_give_same_tensor(tmp_path):
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (60, 80, 3), dtype=np.uint8))
    data = _jpeg_bytes(img)
    path = tmp_path / "x.jpg"
    path.write_bytes(data)
    ref = preprocess(path)
    assert ref.shape == (3, config.IMG_SIZE, config.IMG_SIZE)
    for source in (data, io.BytesIO(data), Image.open(io.BytesIO(data))):
        assert torch.equal(preprocess(source), ref)


def test_corrupt_inputs_raise_pil_errors():
    with pytest.raises(UnidentifiedImageError):
        load_image(b"bu bir goruntu degil")
    truncated = _jpeg_bytes(Image.new("RGB", (200, 200), "green"))[:300]
    with pytest.raises(OSError):
        load_image(truncated)


@pytest.mark.skipif(not config.RAW_DIR.exists(), reason="data/raw yok (ham görüntüler indirilmemiş)")
def test_shared_preprocessing_reproduces_stored_embeddings():
    """Ortak ön işleme + omurga, repodaki embedding'leri yeniden üretmeli.

    Her sınıftan 8 rastgele görüntü (seed 42). Tüm 3.306 görüntü için aynı kontrol
    elle de yapıldı; bu test hızlı bir nöbetçidir.
    """
    from zeytingoz.data import load_embeddings
    from zeytingoz.features import create_backbone, embed_batch

    X, _, index = load_embeddings()
    sample = index.groupby("label", group_keys=False).sample(8, random_state=config.SEED)
    try:
        model = create_backbone()
    except Exception as exc:  # ağ yoksa ve ağırlıklar önbellekte değilse
        pytest.skip(f"Omurga ağırlıkları indirilemedi: {exc}")
    tf = build_transform()
    batch = torch.stack([preprocess(config.RAW_DIR / p, tf) for p in sample["path"]])
    E = embed_batch(model, batch)
    S = X[sample.index.to_numpy()]
    cos = (E * S).sum(1) / (np.linalg.norm(E, axis=1) * np.linalg.norm(S, axis=1))
    assert cos.min() > PARITY_COS, f"en düşük kosinüs {cos.min():.6f}"
