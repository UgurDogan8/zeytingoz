"""Dağılım dışı (OOD) eşiği: TRAIN referans, VAL'den eşik. TEST KULLANILMAZ.

1. Referans: train bölmesinin dondurulmuş EfficientNet-B0 embedding'leri (L2 normalize).
2. Val'in train'le ne görüntü (md5) ne yaprak grubu (group_id) paylaşmadığı doğrulanır;
   paylaşsaydı val görüntüleri kendi kardeşlerini bulur, skorlar yapay olarak düşük çıkardı.
3. Skor: en yakın k train embedding'ine ortalama kosinüs uzaklığı.
   Eşik: val skorlarının --percentile. persentili (varsayılan 99 -> gerçek yaprakların ~%1'i reddedilir).
4. Eşik ve meta bilgi app/ood_threshold.json'a yazılır (uygulama ve API bunu okur).
   Geçici bölmede çıktı results/dev/ood/ altına gider ve uygulamayı etkilemez.

Tüm adımlar data.forbid_splits("test") içinde çalışır; test istenirse PermissionError.

Kullanım:
    python scripts/calibrate_ood.py
    python scripts/calibrate_ood.py --k 10 --percentile 99
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz.data import forbid_splits, load_split  # noqa: E402
from zeytingoz.ood import (  # noqa: E402
    K,
    PERCENTILE,
    calibrate,
    check_disjoint,
    file_sha256,
    load_reference,
    md5_list_sha256,
    threshold_report,
)
from zeytingoz.utils import get_logger  # noqa: E402

log = get_logger()


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--percentile", type=float, default=PERCENTILE)
    parser.add_argument("--out", type=Path, default=None, help="Varsayılan: app/ood_threshold.json")
    args = parser.parse_args(argv)

    dev = config.using_dev_split()
    out = args.out or (config.output_dir("ood") / "ood_threshold.json" if dev else config.OOD_THRESHOLD_JSON)

    with forbid_splits("test"):
        reference, idx_tr = load_reference()
        X_va, _, idx_va = load_split("val")
        check_disjoint(idx_tr, idx_va)
        log.info(f"Referans (train) {len(reference)}, val {len(X_va)}; md5 ve group_id ayrık"
                 + (" [GEÇİCİ bölme]" if dev else ""))

        detector, val_scores = calibrate(reference, X_va, k=args.k, percentile=args.percentile)

    report = threshold_report(
        detector, val_scores, args.percentile,
        embeddings_sha256=file_sha256(config.embeddings_path()),
        reference_md5_sha256=md5_list_sha256(idx_tr["md5"]),
        dev_split=dev,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log.info(f"Eşik {report['threshold']:.4f} (k={args.k}, val {args.percentile:g}. persentil) | "
             f"val yanlış red %{report['val_false_reject_rate'] * 100:.2f} | val skor medyanı "
             f"{float(np.median(val_scores)):.4f}")
    log.info(f"Yazıldı: {out}")
    return report


if __name__ == "__main__":
    main()
