"""Holdout ön kaydını yazar: results/final/preregistration.json. TEST HİÇ YÜKLENMEZ.

İçerik: final konfigürasyon (tüm hiperparametreler, kaynak deneme), eğitim planı (train+val),
sabit eşikler (çekimser kalma ve OOD), veri/eşik dosyalarının ve değerlendirme kodunun sha256'ları,
önceden belirlenen raporlar ve istatistikler, değişmezlik kuralı ve veri kararları.
İnsan okunur karşılığı: docs/holdout_preregistration.md.

evaluate_holdout.py gerçek bölmede bu dosyayı okur; özetlerden biri tutmazsa çalışmaz.
Ön kayıt bir kez yazılır. --force yoktur: var olan ön kayıt yalnızca bir DEĞİŞİKLİK (amendment) olarak,
--amend <eski ön kaydın commit'i> ile yenilenir. Eski sürüm git'te kalır; yenisi ona sha256'sıyla atıf yapar.
Değişiklik model, parametreler, eğitim planı, eşikler, veri dosyalarının özetleri (A9 bölmesi), bootstrap
ayarları ve raporlanacaklar listesini DEĞİŞTİREMEZ; bunlardan biri farklıysa script yazmayı reddeder.
Değişikliğin gerekçesi docs/holdout_preregistration_amendment.md'de belgelenir.

Kullanım (önce select_abstention_threshold.py, temiz çalışma ağacında):
    python scripts/write_preregistration.py
    python scripts/write_preregistration.py --amend 078b677     # değişiklik 1
"""
from __future__ import annotations

import argparse
import hashlib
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
    "Test bölmesi tek kez kullanılır; --force yoktur. Test yüklenmeden önce git ortak dizininde tek kullanım "
    "işareti atomik olarak (O_CREAT | O_EXCL) oluşturulur ve results/holdout_log.csv'ye 'başladı' yazılır.",
    "Holdout sonrası yapılacak her ek analiz 'ön kayıt dışı (keşifsel)' olarak etiketlenir.",
    "Ön kayıttan sapma gerekirse (ör. kod hatası) sapma ve gerekçesi belgelenir; eski ön kayıt silinmez, yenisi "
    "write_preregistration.py --amend ile ayrı bir commit'te üretilir.",
]
# Değişikliğin (amendment) değiştiremeyeceği alanlar
FROZEN_FIELDS = ("final_model", "training", "thresholds", "reports", "outputs", "command", "data_decisions")
FROZEN_STATISTICS = ("unit", "repeats", "seed", "level", "method")
AMENDMENT_DOC = "docs/holdout_preregistration_amendment.md"
AMENDMENTS = {
    1: {
        "reason": "Ömer'in holdout güvenlik incelemesi (078b677 üzerine); bulgular doğrulandı.",
        "changes": [
            "Test verisi belleğe hiç girmez: load_split embedding dosyasını mmap_mode='r' ile açıp yalnızca istenen "
            "satırları kopyalar; index'in etiketli sütunları yalnızca istenen bölme için okunur.",
            "--force kaldırıldı. Resmî olmayan deneme modu ayrı klasöre yazar, yalnızca A9 testinden ayrık "
            "sentetik bölmeyle çalışır.",
            "Tek kullanım atomik ve bütün worktree'leri kapsar: git ortak dizininde O_CREAT | O_EXCL işaret "
            "dosyası, test yüklenmeden önce; log'daki 'başladı' satırı korunur.",
            "Bootstrap: tanımsız metrikler 0 değil NaN; güven aralığı tanımlı tekrarlardan, her metrik için "
            "geçerli tekrar sayısı (n_valid / n_boot) raporlanır.",
        ],
        "unchanged": [
            "model ve tüm hiperparametreler", "eğitim planı (train+val, 2.809 görüntü)",
            "A9 bölmesi ve veri dosyalarının sha256'ları", "çekimser kalma eşiği 0,57",
            "OOD eşiği 0,30764320492744446", "raporlanacak metrik listesi ve çıktılar",
            "bootstrap ayarları (group_id, 1.000 tekrar, seed 42, %95, yüzdelik)",
        ],
    },
}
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
            "undefined": ("bir bootstrap örneğinde tanımsız metrik NaN (0 değil); güven aralığı tanımlı tekrarlardan, "
                          "her metrik için n_valid / n_boot raporlanır"),
        },
        "single_use_guard": {
            "marker": f"<git rev-parse --git-common-dir>/{H.SINGLE_USE_MARKER_NAME}",
            "creation": "os.open(O_CREAT | O_EXCL), test yüklenmeden önce; dosya varsa çalışma reddedilir",
            "scope": "bu klonun bütün worktree'leri; diğer klonlar için commit'lenen log ve results/holdout/",
            "force": "yok",
        },
        "reports": REPORTS,
        "outputs": OUTPUTS,
        "command": ("python scripts/evaluate_holdout.py --model logreg --params "
                    f"'{json.dumps(params)}'"),
        "rules": RULES,
        "data_decisions": DATA_DECISIONS,
    }


def frozen_differences(old: dict, new: dict) -> list[str]:
    """Bir değişikliğin (amendment) dokunamayacağı alanlardan farklı olanlar (boş liste = uygun)."""
    diffs = [field for field in FROZEN_FIELDS if old.get(field) != new.get(field)]
    if old["hashes"]["data"] != new["hashes"]["data"]:
        diffs.append("hashes.data (A9 bölmesi, embedding'ler ve eşik dosyaları)")
    old_boot, new_boot = old["statistics"]["bootstrap"], new["statistics"]["bootstrap"]
    diffs += [f"statistics.bootstrap.{k}" for k in FROZEN_STATISTICS if old_boot.get(k) != new_boot.get(k)]
    if old["statistics"].get("ece_bins") != new["statistics"].get("ece_bins"):
        diffs.append("statistics.ece_bins")
    return diffs


def previous_preregistration(commit: str) -> tuple[dict, dict]:
    """Değiştirilen ön kaydın git'teki hâli (çalışma kopyası değil) ve kimliği."""
    rel = "results/final/" + H.PREREGISTRATION_NAME
    try:
        full = subprocess.run(["git", "rev-parse", "--verify", f"{commit}^{{commit}}"], cwd=config.ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
        blob = subprocess.run(["git", "show", f"{full}:{rel}"], cwd=config.ROOT, capture_output=True,
                              check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        sys.exit(f"{commit}: commit ya da o commit'te {rel} bulunamadı.")
    old = json.loads(blob.decode("utf-8"))
    return old, {"commit": full, "file": rel, "sha256": hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest(),
                 "created": old.get("created"), "based_on_commit": old.get("based_on_commit")}


def amend(new: dict, commit: str) -> dict:
    """Yeni ön kaydı, değiştirdiği ön kayda atıf ve kod özeti farklarıyla tamamlar."""
    old, ref = previous_preregistration(commit)
    new = json.loads(json.dumps(new))  # JSON'a yazılıp okunmuş hâliyle karşılaştır
    diffs = frozen_differences(old, new)
    if diffs:
        sys.exit("Değişiklik, değişmemesi gereken alanlara dokunuyor; ön kayıt yazılmadı:\n"
                 + "\n".join(f"  - {d}" for d in diffs))
    number = int(old.get("amendment", {}).get("number", 0)) + 1
    if number not in AMENDMENTS:
        sys.exit(f"Değişiklik {number} için gerekçe ve değişiklik listesi AMENDMENTS'te yok.")
    old_code, new_code = old["hashes"]["code"], new["hashes"]["code"]
    code_changes = {rel: {"old": old_code.get(rel), "new": digest}
                    for rel, digest in new_code.items() if old_code.get(rel) != digest}
    new["amendment"] = {"number": number, "amends": ref, "document": AMENDMENT_DOC, **AMENDMENTS[number],
                        "code_hash_changes": code_changes}
    return new


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--amend", metavar="COMMIT", default=None,
                        help="Var olan ön kaydı değiştir (amendment): değiştirilen ön kaydın commit'i, ör. 078b677")
    args = parser.parse_args(argv)

    out = H.final_dir(H.PREREGISTRATION_NAME)
    if out.exists() and not args.amend:
        sys.exit(f"{out} zaten var. Ön kayıt üzerine yazılmaz; değişiklik gerekiyorsa --amend <commit> ile "
                 f"ve {AMENDMENT_DOC}'de belgeleyerek.")
    if args.amend and not out.exists():
        sys.exit(f"--amend: değiştirilecek ön kayıt yok ({out}).")
    abstention_path = H.final_dir(H.ABSTENTION_NAME)
    if not abstention_path.exists():
        sys.exit(f"{abstention_path} yok. Önce: python scripts/select_abstention_threshold.py")
    prereg = build(json.loads(abstention_path.read_text(encoding="utf-8")))
    if args.amend:
        prereg = amend(prereg, args.amend)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(prereg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Yazıldı: {out} (commit {prereg['based_on_commit'][:10]}, dirty={prereg['git_dirty']})")
    return prereg


if __name__ == "__main__":
    main()
