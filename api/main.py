"""ZeytinGöz tahmin API'si (FastAPI).

Çalıştırma (repo kökünden):
    uvicorn api.main:app --port 8000
    # Swagger arayüzü: http://127.0.0.1:8000/docs

Model paketi ZEYTINGOZ_MODEL ortam değişkeninden (yerel yol veya URL) okunur;
verilmezse yerel models/final_logreg.joblib, yoksa model-v1 Release'i kullanılır (sha256 doğrulanır). Model ve OOD referans indeksi (train
embedding'leri + app/ood_threshold.json) uygulama açılırken bir kez kurulur.

Yanıttaki is_ood = True ise görüntü zeytin yaprağına benzemiyor (dağılım dışı): label ve
probabilities yine döner ama istemci bunları teşhis olarak GÖSTERMEMELİ.

Hata kodları (POST /predict):
    400  boş dosya
    413  dosya çok büyük (MAX_UPLOAD_BYTES) veya çözünürlüğü 40 megapikselden yüksek
    415  içerik türü görüntü değil (image/* bekleniyor)
    422  görüntü bozuk, yarıda kesilmiş, görüntü değil ya da biçimi desteklenmiyor
         (veya "file" alanı eksik)

Görüntü, modele verilmeden önce zeytingoz.image_validation.validate_image_bytes ile doğrulanır
(Streamlit uygulamasıyla aynı fonksiyon). Görüntü hatalarında yanıt:
    {"detail": {"error": "<neden>", "message": "Dosya okunamadı. ...", "detail": "<ayrıntı>"}}
<neden>: not_image, unsupported_format, corrupt, too_large.
    503  model veya OOD referans indeksi yüklenemedi
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

from zeytingoz import config
from zeytingoz.image_validation import INVALID_IMAGE_MESSAGE, InvalidImage, validate_image_bytes
from zeytingoz.inference import Predictor, default_model_source
from zeytingoz.ood import OODDetector

log = logging.getLogger("uvicorn.error")

MAX_UPLOAD_BYTES = config.MAX_UPLOAD_MB * 1024 * 1024


class Prediction(BaseModel):
    label: str = Field(description="Sınıf kodu", examples=["healthy"])
    label_tr: str = Field(description="Türkçe sınıf adı", examples=["Sağlıklı"])
    probabilities: dict[str, float] = Field(
        description="Her sınıfın olasılığı (toplam 1)",
        examples=[{"healthy": 0.93, "aculus_olearius": 0.05, "peacock_spot": 0.02}],
    )
    confidence: float = Field(description="En yüksek olasılık", examples=[0.93])
    ood_score: float | None = Field(
        description="Dağılım dışı skoru: en yakın 10 eğitim yaprağına ortalama kosinüs uzaklığı (düşük = yaprağa benziyor)",
        examples=[0.17],
    )
    is_ood: bool | None = Field(
        description="True ise görüntüde zeytin yaprağı algılanmadı; teşhis gösterilmemeli",
        examples=[False],
    )


class Health(BaseModel):
    status: str
    model: str | None = None
    purpose: str | None = None
    classes: list[str] = list(config.CLASSES)
    detail: str | None = None


def load_ood_detector() -> OODDetector:
    return OODDetector.from_threshold_file()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor, app.state.model_error = None, None
    source = default_model_source()
    try:
        # OOD koruması olmadan teşhis vermek tam da kapatılan açık: indeks kurulamazsa model de servis dışı.
        app.state.predictor = Predictor.load(source, ood=load_ood_detector())
        log.info(f"Model yüklendi: {source} ({app.state.predictor.model_name})")
    except Exception as exc:  # uygulama yine açılır; /health 503 döner
        app.state.model_error = f"{type(exc).__name__}: {exc}"
        log.error(f"Model yüklenemedi ({source}): {app.state.model_error}")
    yield


app = FastAPI(
    title="ZeytinGöz API",
    description="Zeytin yaprağı fotoğrafından hastalık teşhisi: sağlıklı / Aculus olearius / halkalı leke.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=Health, responses={503: {"model": Health}})
def health():
    predictor: Predictor | None = app.state.predictor
    if predictor is None:
        body = Health(status="model_unavailable", detail=app.state.model_error)
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=body.model_dump())
    return Health(status="ok", model=predictor.model_name, purpose=predictor.meta.get("purpose"))


@app.post(
    "/predict",
    response_model=Prediction,
    responses={400: {}, 413: {}, 415: {}, 422: {}, 503: {}},
)
def predict(file: UploadFile = File(..., description="Yaprak fotoğrafı (JPEG, PNG, ...)")):
    # Senkron uç nokta: FastAPI bunu iş parçacığı havuzunda çalıştırır, model çağrısı
    # olay döngüsünü kilitlemez.
    predictor: Predictor | None = app.state.predictor
    if predictor is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Model yüklenemedi; /health'e bakın.")

    content_type = (file.content_type or "").lower()
    if not content_type.startswith("image/"):
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Görüntü dosyası bekleniyor (image/*), gelen içerik türü: {content_type or 'yok'}.",
        )

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Dosya boş.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, f"Dosya çok büyük; en fazla {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )

    try:
        validate_image_bytes(data)
    except InvalidImage as exc:
        code = status.HTTP_413_CONTENT_TOO_LARGE if exc.reason == "too_large" else status.HTTP_422_UNPROCESSABLE_CONTENT
        raise HTTPException(code, {"error": exc.reason, "message": exc.message, "detail": exc.detail}) from exc

    try:
        return predictor.predict(data)
    except (Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        # Doğrulamadan geçen ama modelin okuyamadığı nadir dosyalar için son savunma hattı.
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            {"error": "corrupt", "message": INVALID_IMAGE_MESSAGE, "detail": "Görüntü modele verilemedi."},
        ) from exc
