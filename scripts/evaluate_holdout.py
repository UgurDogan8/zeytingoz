"""Holdout testi: seçilen modeli train+val ile yeniden eğitir, test bölmesinde BİR KEZ değerlendirir.

İki mod vardır (ön kayıt değişikliği 1, docs/holdout_preregistration_amendment.md):

RESMÎ holdout (gerçek A9 bölmesi, data/processed/splits.csv) — test seti yalnızca bir kez kullanılır:
- --force YOKTUR. results/holdout/ varsa, log'da kayıt varsa ya da tek kullanım işareti varsa
  script çalışmaz ve testin daha önce ne zaman kullanıldığını gösterir.
- İşaret: `git rev-parse --git-common-dir` altındaki zeytingoz_holdout_used.json, test yüklenmeden
  ÖNCE os.open(O_CREAT | O_EXCL) ile atomik olarak oluşturulur. Ortak git dizini bütün worktree'lerde
  aynıdır; aynı anda başlayan iki çalıştırmadan yalnızca biri geçer.
- Ardından, yine test yüklenmeden önce, results/holdout_log.csv'ye "başladı" satırı yazılır;
  çalıştırma bitince aynı satır sonuçlarla "tamamlandı" olur. Yarıda kesilen çalıştırma da kullanım sayılır.

DENEME modu (resmî DEĞİL; ZEYTINGOZ_SPLITS_PATH ile sentetik bölme):
- Çıktılar her seferinde ayrı bir klasöre yazılır: results/dev/holdout_trial/<zaman>/ (git dışı).
- Sentetik bölmenin train/val/test satırlarında gerçek A9 test görüntüsü ya da grubu varsa çalışmaz:
  deneme modu gerçek teste asla dokunmaz. Tekrar çalıştırılabilir; işaret dosyası kullanılmaz.

--dry-run neyin çalışacağını gösterir. Test bölmesinin etiketleri, embedding'leri ve tahminleri
YÜKLENMEZ (forbid_splits("test")): embedding dosyası mmap_mode="r" ile açılır ve yalnızca train/val
satırları kopyalanır; index'in etiketli sütunları yalnızca train/val satırları için okunur. Test için
yalnızca splits.csv'deki md5'ler ve index'teki group_id'ler okunur (sayı ve kesişim denetimi için).
Log'a ve işarete yazmaz.

Ön kayıt (docs/holdout_preregistration.md, results/final/preregistration.json):
- Gerçek bölmede zorunludur. Model, parametreler, embedding/index/splits dosyaları, OOD ve çekimser
  kalma eşiği dosyaları ve değerlendirme kodu ön kayıttaki sha256'larla birebir aynı olmalı;
  değilse script çalışmaz (--dry-run uyuşmazlıkları listeler).
- Sabit eşikler ve bootstrap ayarları ön kayıttan okunur; komut satırından değiştirilemez.

Gerçek holdout testi, model seçim kararından sonra açık --model ve --params ile yapılır.
--from-results (arama sonuçlarından en iyisini seçmek) yalnızca deneme modunda kullanılabilir.

Çıktılar (resmî: results/holdout/, deneme: results/dev/holdout_trial/<zaman>/):
    metrics.json            tüm metrikler + sınıf bazlı rapor + ön kayıtlı metrikler ve güven aralıkları
    bootstrap_ci.csv        ön kayıtlı her skaler: nokta tahmini, group_id bootstrap %95 GA
    confusion_matrix.png    sayı ve normalize (satır = gerçek sınıf)
    roc_curves.png          sınıf başına ROC (bire karşı hepsi)
    test_predictions.csv    md5, path, group_id, y_true, y_pred, olasılıklar, güven, cevap verildi mi,
                            OOD skoru ve kararı (hata analizi için)
Ayrıca model paketi: models/final_<model>.joblib (geçici bölmede models/dev_holdout_<model>.joblib).
--calibration ile paket, calibrate_threshold.py'nin seçtiği kalibrasyonla (train+val gruplu katları) kurulur.
Final lojistik regresyonda kalibrasyon yoktur (ön kayıt); --calibration verilmez.

Kullanım:
    python scripts/evaluate_holdout.py --model logreg --params '{"C": 0.03815823389432584, "class_weight": null}' --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, confusion_matrix, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zeytingoz import config  # noqa: E402
from zeytingoz import holdout as H  # noqa: E402
from zeytingoz.data import forbid_splits, load_split  # noqa: E402
from zeytingoz.inference import save_bundle  # noqa: E402
from zeytingoz.metrics import compute_metrics, per_class_report  # noqa: E402
from zeytingoz.models import CALIBRATION_METHODS, MODEL_LABELS, MODEL_NAMES, build_model, group_fit_params  # noqa: E402
from zeytingoz.objective import cv_folds  # noqa: E402
from zeytingoz.ood import K as OOD_K, OODDetector  # noqa: E402
from zeytingoz.plotting import SEQUENTIAL_CMAP, TEXT, TEXT_2, legend, save, style_axes  # noqa: E402
from zeytingoz.analysis import load_search_results  # noqa: E402
from zeytingoz.utils import set_seed  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (plotting Agg arka ucunu ayarladıktan sonra)

LOG_COLUMNS = ["timestamp", "mode", "model", "params", "calibration", "git_commit", "git_dirty", "split_file",
               "split_md5", "n_trainval", "n_test", "f1_macro", "status", "preregistration_sha256", "output_dir"]
STARTED, COMPLETED = "başladı", "tamamlandı"
OFFICIAL, TRIAL = "resmî", "deneme"
TRAINING_SPLITS = ("train", "val", "test")  # deneme bölmesinde kullanılan satırlar (diğerleri, ör. "reserved", okunmaz)


# --- Yardımcılar ---------------------------------------------------------------------
def git_state() -> tuple[str, bool | None]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=config.ROOT, capture_output=True,
                                    text=True, check=True).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "bilinmiyor", None


def file_md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def best_from_results(results_dir: Path) -> tuple[str, dict]:
    try:
        df = load_search_results(results_dir)
    except ValueError as exc:
        sys.exit(str(exc))
    if df.empty:
        sys.exit(f"{results_dir} altında doğrulanmış arama sonucu yok.")
    best = df.loc[df["f1_macro_mean"].idxmax()]
    return best["model"], json.loads(best["params"])


def previous_uses(log_path: Path) -> pd.DataFrame:
    return pd.read_csv(log_path) if log_path.exists() else pd.DataFrame(columns=LOG_COLUMNS)


def describe_uses(uses: pd.DataFrame) -> str:
    return "\n".join(
        f"  - {r.timestamp} | {r.model} {r.params} | commit {str(r.git_commit)[:10]} | macro-F1 {r.f1_macro:.4f}"
        f" | {getattr(r, 'status', COMPLETED)}"
        for r in uses.itertuples()
    )


def write_log(uses: pd.DataFrame, row: dict, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([uses, pd.DataFrame([row])], ignore_index=True).reindex(columns=LOG_COLUMNS).to_csv(log_path, index=False)


def heldout_members() -> pd.DataFrame:
    """Test bölmesinin YALNIZCA md5 ve group_id'si: etiket, embedding ve tahmin okunmaz.

    --dry-run sayıyı ve train/val ile kesişimi bununla denetler; load_split("test") çağrılmaz.
    """
    splits = pd.read_csv(config.SPLITS_PATH, usecols=["md5", "split"])
    index = pd.read_csv(config.embeddings_index_path(), usecols=["md5", "group_id"])
    test_md5 = set(splits.loc[splits["split"] == "test", "md5"])
    members = index[index["md5"].isin(test_md5)].reset_index(drop=True)
    if len(members) != len(test_md5):
        sys.exit(f"splits.csv'deki {len(test_md5)} test görüntüsünün {len(test_md5) - len(members)} tanesi index'te yok.")
    return members


def check_trial_split() -> None:
    """Deneme modu gerçek A9 testine asla dokunmaz: sentetik bölmenin train/val/test satırlarında
    A9 test görüntüsü (md5) ya da A9 test grubu (group_id) olamaz. Yalnızca md5/split/group_id okunur."""
    if not config.DEFAULT_SPLITS_PATH.exists():
        return  # resmî bölme yoksa korunacak A9 testi de yok
    official = pd.read_csv(config.DEFAULT_SPLITS_PATH, usecols=["md5", "split"])
    trial = pd.read_csv(config.SPLITS_PATH, usecols=["md5", "split"])
    index = pd.read_csv(config.embeddings_index_path(), usecols=["md5", "group_id"])
    a9_md5 = set(official.loc[official["split"] == "test", "md5"])
    used_md5 = set(trial.loc[trial["split"].isin(TRAINING_SPLITS), "md5"])
    a9_groups = set(index.loc[index["md5"].isin(a9_md5), "group_id"])
    used_groups = set(index.loc[index["md5"].isin(used_md5), "group_id"])
    shared_md5, shared_groups = a9_md5 & used_md5, a9_groups & used_groups
    if shared_md5 or shared_groups:
        sys.exit(f"Deneme bölmesi gerçek A9 testine dokunuyor ({len(shared_md5)} görüntü, {len(shared_groups)} grup). "
                 "Deneme modu yalnızca A9 test görüntülerini ve gruplarını train/val/test dışında tutan "
                 "(ör. split='reserved') sentetik bir bölmeyle çalışır.")


def official_marker() -> Path:
    try:
        return H.single_use_marker()
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Git ortak dizini bulunamadı ({exc}); resmî holdout yalnızca git çalışma ağacında, "
                 "tek kullanım işaretiyle çalışır.")


def usage_evidence(marker: Path, out_dir: Path, uses: pd.DataFrame) -> list[str]:
    """Resmî testin daha önce kullanıldığına dair her kanıt (boş liste = hiç kullanılmamış)."""
    evidence = []
    if marker.exists():
        evidence.append(f"tek kullanım işareti var: {marker}")
    if out_dir.exists():
        evidence.append(f"çıktı klasörü var: {out_dir}")
    if len(uses):
        evidence.append(f"log'da {len(uses)} kayıt var")
    return evidence


def load_settings(dev: bool, model_name: str, params: dict, calibration: str | None,
                  prereg_path: Path | None) -> dict:
    """Sabit eşikler ve istatistik ayarları. Gerçek bölmede ön kayıttan okunur ve doğrulanır.

    Geçici bölmede ön kayıt verilmezse (yalnızca deneme): OOD eşiği app/ood_threshold.json'dan,
    çekimser kalma eşiği results/dev/final/ varsa oradan, yoksa config.DEFAULT_ABSTAIN_THRESHOLD.
    """
    if prereg_path is None and not dev:
        prereg_path = config.ROOT / "results" / "final" / H.PREREGISTRATION_NAME
    if prereg_path is None:
        abstention = H.final_dir(H.ABSTENTION_NAME)
        return {
            "preregistration": None, "preregistration_sha256": None, "problems": [],
            "abstention_threshold": (json.loads(abstention.read_text(encoding="utf-8"))["threshold"]
                                     if abstention.exists() else config.DEFAULT_ABSTAIN_THRESHOLD),
            "ood_threshold": json.loads(config.OOD_THRESHOLD_JSON.read_text(encoding="utf-8"))["threshold"],
            "n_boot": H.BOOTSTRAP_REPEATS, "seed": H.BOOTSTRAP_SEED, "level": H.CI_LEVEL, "ece_bins": H.ECE_BINS,
        }
    prereg_path = Path(prereg_path)
    if not prereg_path.exists():
        sys.exit(f"Ön kayıt yok: {prereg_path}. Gerçek holdout ön kayıttan sonra çalışır "
                 "(docs/holdout_preregistration.md, scripts/write_preregistration.py).")
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    problems = H.verify_preregistration(prereg, model_name, params)
    if bool(prereg.get("dev_split")) != dev:
        problems.append(f"ön kayıt dev_split={prereg.get('dev_split')}, bu çalıştırma dev_split={dev}")
    if calibration not in (None, prereg["final_model"]["calibration"]):
        problems.append(f"kalibrasyon: ön kayıtta {prereg['final_model']['calibration']}, bu çalıştırmada {calibration}")
    stats = prereg["statistics"]
    return {
        "preregistration": str(prereg_path), "preregistration_sha256": H.content_sha256(prereg_path),
        "problems": problems,
        "abstention_threshold": float(prereg["thresholds"]["abstention"]["threshold"]),
        "ood_threshold": float(prereg["thresholds"]["ood"]["threshold"]),
        "n_boot": int(stats["bootstrap"]["repeats"]), "seed": int(stats["bootstrap"]["seed"]),
        "level": float(stats["bootstrap"]["level"]), "ece_bins": int(stats["ece_bins"]),
    }


def ood_detector(dev: bool, X_train: np.ndarray, threshold: float) -> OODDetector:
    """Uygulamadaki OOD dedektörü: train referansı, sabit eşik. Test kullanılmaz.

    Gerçek bölmede app/ood_threshold.json'dan kurulur (embedding ve train md5 özetleri doğrulanır).
    """
    if dev:
        return OODDetector(X_train, k=OOD_K, threshold=threshold)
    detector = OODDetector.from_threshold_file(config.OOD_THRESHOLD_JSON)
    if detector.threshold != threshold:
        sys.exit(f"OOD eşiği ön kayıttakinden farklı: {detector.threshold} != {threshold}.")
    return detector


def calibration_check(calibration: str | None) -> str | None:
    """Kalibrasyon JSON'undaki yöntemle uyuşmazlık varsa uyarı metni (eşik o yönteme göre seçildi)."""
    path = config.output_dir("calibration", "abstain_threshold.json")
    if not path.exists():
        return None
    chosen = json.loads(path.read_text(encoding="utf-8")).get("calibration")
    if chosen != calibration:
        return (f"UYARI: çekimser kalma eşiği '{chosen}' kalibrasyonuyla seçildi ({path}); "
                f"bu çalıştırma '{calibration or 'varsayılan'}' kullanıyor. Aynı yöntem için --calibration {chosen} verin.")
    return None


def finetuned_spec(path: Path, dev: bool) -> tuple[str, dict, dict]:
    """Fine-tune ağırlıklarının holdout'a uygunluğunu denetler: train+val ile yeniden eğitilmiş ve
    aynı bölme dosyasıyla üretilmiş olmalı (yoksa test görüntüleri eğitimde görülmüş olabilir)."""
    if not Path(path).exists():
        sys.exit(f"Ağırlık dosyası yok: {path}")
    from zeytingoz.finetune import ARCH  # torch yalnızca bu yolda gerekir
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("arch") != ARCH:
        sys.exit(f"{path} bir ZeytinGöz fine-tune ağırlık dosyası değil.")
    meta = ckpt["meta"]
    if meta.get("split_md5") != file_md5(config.SPLITS_PATH):
        sys.exit("Ağırlıklar başka bir bölme dosyasıyla eğitilmiş (split_md5 uyuşmuyor); test görüntüleri "
                 "eğitimde görülmüş olabilir. Aynı bölmeyle yeniden eğitin.")
    if not meta.get("refit"):
        message = ("Ağırlıklar train+val ile yeniden eğitilmemiş. Protokol: "
                   "finetune.py --refit-trainval --from-run <çalıştırma>.")
        if not dev:
            sys.exit(message)
        print(f"UYARI (geçici bölme): {message}")
    params = {"weights": Path(path).name, "run": meta.get("run"), "refit": meta.get("refit"),
              "epochs": meta.get("epochs"), "unfreeze_blocks": meta.get("unfreeze_blocks")}
    return "finetune_effb0", params, meta


def predict_finetuned(path: Path, idx_te: pd.DataFrame, device_name: str) -> np.ndarray:
    from zeytingoz import finetune as ft

    device = ft.get_device(device_name)
    model, _ = ft.load_checkpoint(path, device)
    ds = ft.LeafImages(idx_te["path"].tolist(), idx_te["label_id"].to_numpy(), ft.eval_transform())
    if not (config.RAW_DIR / idx_te["path"].iloc[0]).exists():
        sys.exit("Ham görüntüler (data/raw) yok; fine-tune modeli görüntülerle değerlendirilir.")
    return ft.predict_proba(model, ft.make_loader(ds, 32, False, config.SEED, 0), device)


# --- Grafikler -----------------------------------------------------------------------
def plot_confusion(y_true, y_pred, path: Path) -> None:
    labels = [config.CLASS_LABELS_TR[c] for c in config.CLASSES]
    cm = confusion_matrix(y_true, y_pred, labels=range(len(config.CLASSES)))
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, data, title, fmt in (
        (axes[0], cm, "Karmaşıklık matrisi (sayı)", lambda v: f"{v:d}"),
        (axes[1], cm_norm, "Karmaşıklık matrisi (satıra göre oran)", lambda v: f"{v:.2f}".replace(".", ",")),
    ):
        ax.imshow(cm_norm, cmap=SEQUENTIAL_CMAP, vmin=0, vmax=1)  # renk her iki panelde orana göre
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, fmt(data[i, j]), ha="center", va="center", fontsize=11,
                        color="white" if cm_norm[i, j] > 0.6 else TEXT)
        style_axes(ax, title, "Tahmin", "Gerçek")
        ax.grid(False)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
    save(fig, path)


def plot_roc(y_true, proba, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    # Eğriler sol üst köşeye yapışık olduğunda farkı görmek için yakınlaştırma penceresi
    zoom = ax.inset_axes([0.42, 0.28, 0.5, 0.42])
    for i, cls in enumerate(config.CLASSES):
        fpr, tpr, _ = roc_curve(y_true == i, proba[:, i])
        area = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=config.CLASS_COLORS[cls], linewidth=2,
                label=f"{config.CLASS_LABELS_TR[cls]} (AUC {area:.3f})".replace(".", ","))
        zoom.plot(fpr, tpr, color=config.CLASS_COLORS[cls], linewidth=1.5)
    ax.plot([0, 1], [0, 1], color=TEXT_2, linestyle="--", linewidth=1)
    zoom.set_xlim(0, 0.1)
    zoom.set_ylim(0.8, 1.005)
    zoom.set_title("Yakınlaştırma: FPR 0–0,1", fontsize=8, color=TEXT_2)
    zoom.tick_params(colors=TEXT_2, labelsize=7, length=0)
    zoom.grid(True, color="#e6e6e6", linewidth=0.6)
    style_axes(ax, "ROC eğrileri (bire karşı hepsi)", "Yanlış pozitif oranı (1 − özgüllük)",
               "Doğru pozitif oranı (duyarlılık)")
    legend(ax, loc="lower right")
    save(fig, path)


# --- Ana akış ------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> dict | None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODEL_NAMES)
    parser.add_argument("--params", type=json.loads, default=None, help='JSON, ör. \'{"C": 0.01}\'')
    parser.add_argument("--from-results", action="store_true",
                        help="Arama sonuçlarındaki en iyi konfigürasyon (YALNIZCA geçici bölmede)")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="--from-results için grid, random ve bayes alt dizinlerini içeren HPO kökü (varsayılan: results/smoke)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Neyin çalışacağını ve ön kayıt denetimini göster; test etiket/tahminlerini yükleme")
    parser.add_argument("--no-bundle", action="store_true", help="Model paketini kaydetme")
    parser.add_argument("--calibration", choices=CALIBRATION_METHODS, default=None,
                        help="Olasılık kalibrasyonu (calibrate_threshold.py'nin seçtiği yöntem). "
                             "Verilmezse aramalardaki varsayılan (svm: Platt, cv=3).")
    parser.add_argument("--finetuned", type=Path, default=None,
                        help="Fine-tune seçildiyse: finetune.py --refit-trainval ağırlık dosyası (.pt)")
    parser.add_argument("--device", default="auto", help="--finetuned için cihaz")
    parser.add_argument("--preregistration", type=Path, default=None,
                        help="Ön kayıt JSON'u (gerçek bölmede varsayılan results/final/preregistration.json)")
    args = parser.parse_args(argv)

    dev = config.using_dev_split()
    finetune_meta = None
    if args.finetuned:
        if args.model or args.from_results or args.calibration:
            parser.error("--finetuned, --model / --from-results / --calibration ile birlikte kullanılmaz.")
        model_name, params, finetune_meta = finetuned_spec(args.finetuned, dev)
    elif args.from_results:
        if not dev:
            sys.exit("--from-results yalnızca geçici bölmede, deneme modunda (ZEYTINGOZ_SPLITS_PATH) kullanılabilir. "
                     "Gerçek holdout testi model seçim kararından sonra açık --model ve --params ile yapılır.")
        model_name, params = best_from_results(args.results_dir or config.RESULTS_DIR / "smoke")
    elif args.model:
        model_name, params = args.model, dict(args.params or {})
    else:
        parser.error("--model (ve --params) verin; --from-results yalnızca geçici bölmede.")

    mode = TRIAL if dev else OFFICIAL
    if dev:
        check_trial_split()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_dir = config.output_dir("holdout_trial", stamp)  # her deneme ayrı klasör; üzerine yazılmaz
        log_path = config.output_dir("holdout_trial_log.csv")
        marker = None
    else:
        out_dir = config.output_dir("holdout")
        log_path = config.output_dir("holdout_log.csv")
        marker = official_marker()

    # Hazırlık: test bölmesinin etiketleri, embedding'leri ve tahminleri burada YÜKLENEMEZ.
    with forbid_splits("test"):
        X_tr, y_tr, idx_tr = load_split("train")
        X_va, y_va, idx_va = load_split("val")
        members = heldout_members()  # yalnızca md5 + group_id
        fit_md5 = set(idx_tr["md5"]) | set(idx_va["md5"])
        if fit_md5 & set(members["md5"]):
            sys.exit("Test görüntüleri train/val ile kesişiyor; bölme dosyasını kontrol edin.")
        groups_fit = np.concatenate([idx_tr["group_id"].to_numpy(), idx_va["group_id"].to_numpy()])
        if set(groups_fit) & set(members["group_id"]):
            sys.exit("Test grupları train/val ile kesişiyor; bölme dosyasını kontrol edin.")
        X_fit = np.concatenate([X_tr, X_va])
        y_fit = np.concatenate([y_tr, y_va])
        settings = load_settings(dev, model_name, params, args.calibration, args.preregistration)
        detector = ood_detector(dev, X_tr, settings["ood_threshold"])

        uses = previous_uses(log_path)
        if finetune_meta is None:
            calibration_note = calibration_check(args.calibration)
        else:
            calibration_note = ("NOT: çekimser kalma eşiği (calibrate_threshold.py) gömülü modeller içindir; "
                                "fine-tune seçilirse eşik fine-tune'un val olasılıklarından ayrıca seçilmeli.")
        print(f"{'DENEME modu, resmî DEĞİL (sentetik bölme, rapora girmez)' if dev else 'RESMÎ holdout, gerçek bölme'}: "
              f"{config.SPLITS_PATH}")
        label = "EfficientNet-B0 fine-tune" if finetune_meta else MODEL_LABELS.get(model_name, model_name)
        print(f"Model: {label} ({model_name}) | parametreler: {params}")
        print(f"Eğitim (train+val): {len(y_fit)} görüntü {np.bincount(y_fit, minlength=3).tolist()} | "
              f"test: {len(members)} görüntü, {members['group_id'].nunique()} grup  (sınıf sırası {config.CLASSES}; "
              "test sınıf dağılımı test yüklenmeden bilinmez)")
        print(f"Kalibrasyon: {'yok (softmax, fine-tune)' if finetune_meta else args.calibration or 'varsayılan (aramalardaki gibi)'}")
        if calibration_note:
            print(calibration_note)
        print(f"Sabit eşikler: çekimser kalma {settings['abstention_threshold']} | OOD {settings['ood_threshold']} | "
              f"bootstrap {settings['n_boot']} tekrar (group_id, seed {settings['seed']}, %{settings['level'] * 100:g} GA) "
              f"| ECE {settings['ece_bins']} kutu")
        if settings["preregistration"]:
            print(f"Ön kayıt: {settings['preregistration']} (sha256 {settings['preregistration_sha256'][:12]}…)")
            if settings["problems"]:
                print("Ön kayıtla UYUŞMAZLIK:\n" + "\n".join(f"  - {p}" for p in settings["problems"]))
            else:
                print("Ön kayıtla uyumlu: model, parametreler, veri/eşik dosyaları ve değerlendirme kodu aynı.")
        else:
            print("Ön kayıt yok (yalnızca geçici bölmede izinli).")
        print(f"Çıktılar: {out_dir} | log: {log_path}")
        evidence = [] if dev else usage_evidence(marker, out_dir, uses)
        if dev:
            print("Deneme modu: tek kullanım işareti kullanılmaz; sentetik bölme A9 testinden ayrık (denetlendi).")
        elif evidence:
            print("Test seti daha önce KULLANILMIŞ; resmî holdout tekrar çalıştırılamaz:\n"
                  + "\n".join(f"  - {e}" for e in evidence))
        else:
            print(f"Tek kullanım işareti: {marker} (yok; test yüklenmeden önce atomik olarak oluşturulacak)")
        if len(uses):
            print(f"Log'daki önceki {'denemeler' if dev else 'kullanımlar'} ({len(uses)}):\n{describe_uses(uses)}")

        if args.dry_run:
            print("Kuru çalıştırma: model eğitilmedi; test etiketleri, embedding'leri ve tahminleri yüklenmedi; "
                  "log'a ve işarete yazılmadı.")
            return None

    if settings["problems"]:
        sys.exit("Ön kayıtla uyuşmazlık var; holdout çalıştırılmadı. Ayrıntı için --dry-run.")
    if evidence:
        sys.exit("Test seti zaten kullanılmış; resmî holdout ikinci kez çalıştırılamaz:\n"
                 + "\n".join(f"  - {e}" for e in evidence))

    calibration_label = "none (softmax)" if finetune_meta else args.calibration or "default"
    commit, dirty = git_state()
    timestamp = datetime.now().isoformat(timespec="seconds")
    row = {"timestamp": timestamp, "mode": mode, "model": model_name, "params": json.dumps(params, sort_keys=True),
           "calibration": calibration_label,
           "git_commit": commit, "git_dirty": dirty, "split_file": str(config.SPLITS_PATH),
           "split_md5": file_md5(config.SPLITS_PATH), "n_trainval": len(y_fit), "n_test": len(members),
           "f1_macro": float("nan"), "status": STARTED,
           "preregistration_sha256": settings["preregistration_sha256"], "output_dir": str(out_dir)}
    if marker is not None:  # test yüklenmeden ÖNCE, atomik: ikinci çalıştırma burada durur
        try:
            H.claim_single_use(marker, {k: row[k] for k in ("timestamp", "model", "params", "git_commit",
                                                            "split_md5", "preregistration_sha256")}
                               | {"pid": os.getpid(), "worktree": str(config.ROOT)})
        except FileExistsError:
            sys.exit(f"Tek kullanım işareti başka bir çalıştırma tarafından oluşturulmuş: {marker}. "
                     "Resmî holdout ikinci kez çalıştırılamaz.")
    write_log(uses, row, log_path)  # test yüklenmeden ÖNCE: yarıda kalan çalıştırma da kullanım sayılır

    set_seed(config.SEED)
    X_te, y_te, idx_te = load_split("test")  # TEST SETİNİN TEK KULLANIMI BURADAN BAŞLAR
    if not set(idx_te["md5"]) <= set(members["md5"]):
        sys.exit("load_split('test') splits.csv'de test olmayan görüntü döndürdü.")
    pipeline, start = None, time.perf_counter()
    if finetune_meta is not None:
        proba = predict_finetuned(args.finetuned, idx_te, args.device)
    else:
        cv_kwargs = {} if model_name == "svm" else {"calibration_cv": cv_folds(y_fit, groups_fit)}
        pipeline = build_model(model_name, dict(params), calibration=args.calibration, **cv_kwargs)
        pipeline.fit(X_fit, y_fit, **group_fit_params(pipeline, groups_fit))
        proba = pipeline.predict_proba(X_te)
    fit_seconds = time.perf_counter() - start
    y_pred = proba.argmax(axis=1)  # sınıf sırası = label_id (0, 1, 2)
    metrics = compute_metrics(y_te, y_pred, proba)

    # Ön kayıtlı metrikler: OOD skoru dondurulmuş embedding'le, train referansına göre (son model ne olursa olsun)
    ood_scores = detector.score(X_te)
    groups_te = idx_te["group_id"].to_numpy()
    preregistered = H.bootstrap_report(
        y_te, proba, ood_scores, groups_te, settings["abstention_threshold"], settings["ood_threshold"],
        n_boot=settings["n_boot"], seed=settings["seed"], level=settings["level"], ece_bins=settings["ece_bins"],
    )

    out_dir.mkdir(parents=True)  # resmî: daha önce yoktu (denetlendi); deneme: zaman damgalı yeni klasör

    report = {
        "timestamp": timestamp, "mode": mode, "output_dir": str(out_dir), "model": model_name, "params": params,
        "dev_split": dev,
        "calibration": calibration_label,
        "split_file": str(config.SPLITS_PATH), "split_md5": row["split_md5"],
        "git_commit": commit, "git_dirty": dirty, "n_trainval": int(len(y_fit)), "n_test": int(len(y_te)),
        "n_test_groups": int(len(np.unique(groups_te))),
        "fit_seconds": round(fit_seconds, 2), "metrics": metrics, "per_class": per_class_report(y_te, y_pred),
        "preregistered": {
            "preregistration": settings["preregistration"],
            "preregistration_sha256": settings["preregistration_sha256"],
            "abstention_threshold": settings["abstention_threshold"],
            "ood_threshold": settings["ood_threshold"],
            "bootstrap": {"unit": "group_id", "repeats": settings["n_boot"], "seed": settings["seed"],
                          "level": settings["level"], "method": "percentile"},
            "ece_bins": settings["ece_bins"],
            "n_abstained": int((proba.max(axis=1) < settings["abstention_threshold"]).sum()),
            "n_ood_rejected": int((ood_scores > settings["ood_threshold"]).sum()),
            "metrics": preregistered,
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame([{"metric": k, **v} for k, v in preregistered.items()]).to_csv(out_dir / "bootstrap_ci.csv",
                                                                               index=False)

    preds = idx_te[["md5", "path", "group_id"]].copy()
    preds["y_true"], preds["y_pred"] = y_te, y_pred
    preds["true_label"] = [config.CLASSES[i] for i in y_te]
    preds["pred_label"] = [config.CLASSES[i] for i in y_pred]
    for i, cls in enumerate(config.CLASSES):
        preds[f"proba_{cls}"] = proba[:, i]
    preds["confidence"] = proba.max(axis=1)
    preds["answered"] = preds["confidence"] >= settings["abstention_threshold"]
    preds["ood_score"] = ood_scores
    preds["is_ood"] = ood_scores > settings["ood_threshold"]
    preds.to_csv(out_dir / "test_predictions.csv", index=False)

    plot_confusion(y_te, y_pred, out_dir / "confusion_matrix.png")
    plot_roc(y_te, proba, out_dir / "roc_curves.png")

    write_log(uses, {**row, "n_test": len(y_te), "f1_macro": round(metrics["f1_macro"], 6), "status": COMPLETED},
              log_path)

    if pipeline is None:
        print("Fine-tune modeli: uygulama paketi (Predictor) gömülü modeller içindir; paket üretilmedi.")
    elif not args.no_bundle:
        name = f"dev_holdout_{model_name}.joblib" if dev else f"final_{model_name}.joblib"
        save_bundle(config.MODELS_DIR / name, pipeline, model_name, params,
                    purpose="dev" if dev else "final", trained_on="train+val", n_samples=len(y_fit))
        print(f"Model paketi: {config.MODELS_DIR / name}")

    def ci(key: str) -> str:
        v = preregistered[key]
        valid = "" if v["n_valid"] == v["n_boot"] else f" ({v['n_valid']}/{v['n_boot']} tanımlı tekrar)"
        return f"{v['estimate']:.4f} [{v['ci_low']:.4f}, {v['ci_high']:.4f}]{valid}"

    print(f"Test macro-F1: {ci('f1_macro')} | doğruluk: {ci('accuracy')} | ROC-AUC: {ci('roc_auc_ovr')} | "
          f"ECE: {ci('ece')}")
    print(f"Çekimser kalma eşiği {settings['abstention_threshold']}: kapsama {ci('abstention_coverage')}, "
          f"cevap verilenlerde doğruluk {ci('abstention_accuracy_answered')}")
    print(f"OOD yanlış red oranı (eşik {settings['ood_threshold']:.5f}): {ci('ood_false_reject_rate')}")
    print("Geçerli bootstrap tekrarı (tanımsız = NaN, GA dışında): " + ", ".join(
        f"{k} {v['n_valid']}/{v['n_boot']}" for k, v in preregistered.items()))
    print(f"Yazıldı: {out_dir} ve {log_path}")
    return report


if __name__ == "__main__":
    main()
