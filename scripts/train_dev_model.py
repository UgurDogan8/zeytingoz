"""Arayüz geliştirmek için GEÇİCİ bir model paketi eğitir ve models/ altına kaydeder.

UYARI: Bu model tüm 3.306 tekil görüntüyle (test bölmesi DAHİL) eğitilir. Yalnızca
Streamlit / API geliştirmek içindir; skorları raporda KULLANILMAZ. Bu yüzden dosya
adında "dev" geçmek zorundadır ve paketin meta verisinde purpose="dev" yazar.

Gerçek model, aramalar bitince train+val ile yeniden eğitilip ayrı bir dosyaya kaydedilecek.

Kullanım:
    python scripts/train_dev_model.py                                   # logreg, C=0.01
    python scripts/train_dev_model.py --model svm --params '{"C": 10, "gamma": 0.0005}'
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.data import load_embeddings  # noqa: E402
from zeytingoz.inference import Predictor, save_bundle  # noqa: E402
from zeytingoz.models import MODEL_NAMES, build_model, group_fit_params  # noqa: E402
from zeytingoz.utils import get_logger, set_seed, timer  # noqa: E402

log = get_logger()

DEFAULT_PARAMS = {"logreg": {"C": 0.01}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="logreg", choices=MODEL_NAMES)
    parser.add_argument("--params", type=json.loads, default=None,
                        help='JSON, ör. \'{"C": 0.01}\'. Verilmezse logreg için C=0.01, diğerlerinde varsayılanlar.')
    parser.add_argument("--out", type=Path, default=None, help="Varsayılan: models/dev_<model>.joblib")
    args = parser.parse_args()

    params = args.params if args.params is not None else DEFAULT_PARAMS.get(args.model, {})
    out = args.out or config.MODELS_DIR / f"dev_{args.model}.joblib"
    if "dev" not in out.name:
        sys.exit(f"Dosya adında 'dev' geçmeli (bu model test verisini de gördü): {out.name}")

    set_seed(config.SEED)
    X, y, index = load_embeddings()
    log.info(f"GEÇİCİ model: {args.model} {params} | {len(y)} görüntünün HEPSİ (test dahil) -> raporda kullanmayın")

    pipeline = build_model(args.model, dict(params))
    with timer("Eğitim", log):
        pipeline.fit(X, y, **group_fit_params(pipeline, index["group_id"].to_numpy()))

    save_bundle(out, pipeline, args.model, params, purpose="dev", trained_on="all_unique_images_incl_test",
                n_samples=len(y))
    size_mb = out.stat().st_size / 1e6

    # Paketin gerçekten yüklenip tahmin ürettiğini doğrula.
    predictor = Predictor.load(out)
    check = predictor.predict_embedding(X[0])
    log.info(f"Yazıldı: {out} ({size_mb:.1f} MB) | yükleme kontrolü: {check['label']} {check['confidence']:.3f}")


if __name__ == "__main__":
    main()
