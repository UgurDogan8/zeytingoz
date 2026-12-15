"""Holdout ön kaydını yazar: results/final/preregistration.json. TEST HİÇ YÜKLENMEZ.

İçerik: final konfigürasyon (tüm hiperparametreler, kaynak deneme), eğitim planı (train+val),
sabit eşikler (çekimser kalma ve OOD), veri/eşik dosyalarının ve değerlendirme kodunun sha256'ları,
önceden belirlenen raporlar ve istatistikler, değişmezlik kuralı ve veri kararları.
İnsan okunur karşılığı: docs/holdout_preregistration.md.

evaluate_holdout.py gerçek bölmede bu dosyayı okur; özetlerden biri tutmazsa çalışmaz.
Ön kayıt bir kez yazılır; var olan dosyanın üzerine yazmak için --force gerekir (sapma olarak belgelenmeli).

Kullanım (önce select_abstention_threshold.py, temiz çalışma ağacında):
    python scripts/write_preregistration.py
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz import holdout as H  # noqa: E402
from zeytingoz.data import forbid_splits, load_split  # noqa: E402
from zeytingoz.models import MODEL_LABELS, build_model  # noqa: E402

VAL_COMPARISON = config.ROOT / "results" / "model_selection" / "val_comparison.csv"

REPORTS = [
    "doğruluk",
    "makro ve ağırlıklı kesinlik, duyarlılık, F1",
    "sınıf bazlı özgüllük (sağlıklı, Aculus olearius, halkalı leke)",
    "ROC-AUC (bire karşı hepsi, makro)",
    "karmaşıklık matrisi (sayı ve satıra göre oran)",
    "sınıf başına ROC eğrileri",
    "yukarıdaki skalerlerin her biri için group_id düzeyinde bootstrap %95 güven aralığı",
    "seçilen çekimser kalma eşiğinde kapsama ve cevap verilenlerde doğruluk (güven aralığıyla)",
    "test görüntülerinde OOD yanlış red oranı (güven aralığıyla)",
    "ECE (15 eşit genişlikte kutu, en yüksek olasılık üzerinden; güven aralığıyla)",
]
OUTPUTS = ["results/holdout/metrics.json", "results/holdout/bootstrap_ci.csv",
           "results/holdout/confusion_matrix.png", "results/holdout/roc_curves.png",
           "results/holdout/test_predictions.csv", "results/holdout_log.csv"]
RULES = [
    "Holdout sonucu ne çıkarsa çıksın model, hiperparametreler, çekimser kalma eşiği, OOD eşiği ve ön işleme "
    "değiştirilmez; sonuçlar olduğu gibi raporlanır.",
    "Test bölmesi tek kez kullanılır; her kullanım results/holdout_log.csv'ye test yüklenmeden önce yazılır.",
    "Holdout sonrası yapılacak her ek analiz 'ön kayıt dışı (keşifsel)' olarak etiketlenir.",
    "Ön kayıttan sapma gerekirse (ör. kod hatası) sapma ve gerekçesi rapora yazılır; eski ön kayıt silinmez.",
]
DATA_DECISIONS = [
    "3.306 tekil görüntünün tamamı tutuldu; hiçbir görüntü çıkarılmadı.",
    "Etiket gürültüsü şüphesi olan 4 görüntünün (1402 ve 1405 grupları, hepsi train'de) arşiv etiketi korundu.",
    "1744 ve 1745 gruplarının birleştirilmesi A9 bölmesinde uygulanmış durumda (data/manual_group_merges.csv).",
]


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "bilinmiyor"


def val_summary(params: dict) -> dict:
    """Final modelin val karşılaştırmasındaki satırı (parametreler eşleşmeli)."""
    df = pd.read_csv(VAL_COMPARISON)
    row = df[df["name"] == f"{MODEL_LABELS[H.FINAL_MODEL]} (dondurulmuş)"]
    if len(row) != 1 or not H.same_params(json.loads(row.iloc[0]["params"]), params):
        raise ValueError(f"{VAL_COMPARISON}: final model satırı bulunamadı ya da parametreler farklı.")
    r = row.iloc[0]
    keys = ["accuracy", "precision_macro", "recall_macro", "specificity_macro", "f1_macro", "f1_weighted", "roc_auc_ovr"]
    return {"file": "results/model_selection/val_comparison.csv", "train_cv_f1_macro_mean": float(r["cv_f1_macro_mean"]),
            "train_cv_f1_macro_std": float(r["cv_f1_macro_std"]),
            "val": {k: float(r[f"{k}_mean"]) for k in keys}, "n_val": int(r["n_val"])}


def build(abstention: dict) -> dict:
    model_name, params, source = H.final_config()
    pipe = build_model(model_name, dict(params), seed=config.SEED)
    with forbid_splits("test"):
        _, y_tr, _ = load_split("train")
        _, y_va, _ = load_split("val")
    splits = pd.read_csv(config.SPLITS_PATH, usecols=["md5", "split"])
    n_test = int((splits["split"] == "test").sum())  # yalnızca sayı; test etiketleri okunmaz
    ood = json.loads(config.OOD_THRESHOLD_JSON.read_text(encoding="utf-8"))
    if not (abstention["model"] == model_name and H.same_params(abstention["params"], params)
            and not abstention["dev_split"] and not abstention["test_loaded"]):
        raise ValueError("abstention_threshold.json final modelle ya da gerçek bölmeyle üretilmemiş.")
    return {
        "title": "ZeytinGöz holdout ön kaydı",
        "document": "docs/holdout_preregistration.md",
        "created": datetime.now().isoformat(timespec="seconds"),
        "based_on_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "dev_split": config.using_dev_split(),
        "final_model": {
            "model": model_name,
            "label": f"EfficientNet-B0 (dondurulmuş) + {MODEL_LABELS[model_name]}",
            "backbone": {"name": config.BACKBONE, "weights": config.BACKBONE_WEIGHTS_URL, "frozen": True,
                         "img_size": config.IMG_SIZE, "embedding_dim": 1280},
            "params": params,
            "source": source,
            "calibration": H.FINAL_CALIBRATION,
            "model_seed": config.SEED,
            "pipeline": {
                "scaler": pipe.named_steps["scaler"].get_params(),
                "classifier": type(pipe.named_steps["clf"]).__name__,
                "classifier_params": pipe.named_steps["clf"].get_params(),
            },
            "selection_evidence": val_summary(params),
        },
        "training": {
            "fit_on": "train+val", "n_train": int(len(y_tr)), "n_val": int(len(y_va)),
            "n_fit": int(len(y_tr) + len(y_va)),
            "test": {"n": n_test, "single_use": True},
        },
        "thresholds": {
            "abstention": {
                "threshold": abstention["threshold"], "rule_text": abstention["rule_text"],
                "candidates": abstention["candidates"], "selected_on": "val (model train'de eğitildi)",
                "val_coverage": abstention["val_coverage"],
                "val_accuracy_answered": abstention["val_accuracy_answered"],
                "file": H.PINNED_DATA["abstention_threshold"],
                "note": "Holdout'ta model train+val ile yeniden eğitilir; eşik değişmeden uygulanır.",
            },
            "ood": {
                "threshold": ood["threshold"], "k": ood["k"], "percentile": ood["percentile"],
                "reference": f"train embedding'leri ({ood['n_reference']})", "rule": ood["rule"],
                "file": H.PINNED_DATA["ood_threshold"],
            },
        },
        "hashes": {**H.pinned_hashes(),
                   "note": "sha256; metin dosyalarında satır sonları LF'ye normalize (git'teki içerikle aynı)."},
        "statistics": {
            "bootstrap": {"unit": "group_id", "repeats": H.BOOTSTRAP_REPEATS, "seed": H.BOOTSTRAP_SEED,
                          "level": H.CI_LEVEL, "method": "percentile",
                          "resampling": "test gruplarını iadeli, grup sayısı kadar çek; gruptaki tüm görüntüler birlikte"},
            "ece_bins": H.ECE_BINS,
            "prediction": "en yüksek olasılıklı sınıf (eşiksiz); çekimser kalma ve OOD ayrı raporlanır",
        },
        "reports": REPORTS,
        "outputs": OUTPUTS,
        "command": ("python scripts/evaluate_holdout.py --model logreg --params "
                    f"'{json.dumps(params)}'"),
        "rules": RULES,
        "data_decisions": DATA_DECISIONS,
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="Var olan ön kaydın üzerine yaz (sapma olarak belgeleyin)")
    args = parser.parse_args(argv)

    out = H.final_dir(H.PREREGISTRATION_NAME)
    if out.exists() and not args.force:
        sys.exit(f"{out} zaten var. Ön kayıt değiştirilmez; gerekirse --force ile ve sapma olarak belgeleyerek.")
    abstention_path = H.final_dir(H.ABSTENTION_NAME)
    if not abstention_path.exists():
        sys.exit(f"{abstention_path} yok. Önce: python scripts/select_abstention_threshold.py")
    prereg = build(json.loads(abstention_path.read_text(encoding="utf-8")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(prereg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Yazıldı: {out} (commit {prereg['based_on_commit'][:10]}, dirty={prereg['git_dirty']})")
    return prereg


if __name__ == "__main__":
    main()
