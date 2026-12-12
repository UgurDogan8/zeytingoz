"""Holdout testi: seçilen modeli train+val ile yeniden eğitir, test bölmesinde BİR KEZ değerlendirir.

Test seti yalnızca bir kez kullanılır. Bunu kanıtlamak için:
- Her çalıştırma tarih, model, parametreler, git commit'i ve bölme dosyasının özetiyle
  results/holdout_log.csv'ye eklenir (bu dosya repoya girer).
- results/holdout/ varsa ya da log'da kayıt varsa script, --force verilmedikçe çalışmaz ve
  testin daha önce ne zaman kullanıldığını gösterir.
- --dry-run neyin çalışacağını gösterir; test setini değerlendirmez, log'a yazmaz.

Gerçek holdout testi, model seçim kararından sonra açık --model ve --params ile yapılır.
--from-results (arama sonuçlarından en iyisini seçmek) yalnızca GEÇİCİ bölmede, deneme içindir.
Geçici bölmede (ZEYTINGOZ_SPLITS_PATH) tüm çıktılar results/dev/ altına yazılır (git dışı).

Çıktılar (results/holdout/):
    metrics.json            tüm metrikler + sınıf bazlı rapor
    confusion_matrix.png    sayı ve normalize (satır = gerçek sınıf)
    roc_curves.png          sınıf başına ROC (bire karşı hepsi)
    test_predictions.csv    md5, path, y_true, y_pred, sınıf adları, olasılıklar (hata analizi için)
Ayrıca model paketi: models/final_<model>.joblib (geçici bölmede models/dev_holdout_<model>.joblib).
--calibration ile paket, calibrate_threshold.py'nin seçtiği kalibrasyonla (train+val gruplu katları) kurulur;
uygulamadaki çekimser kalma eşiği o kalibre olasılıklara göre seçildiği için ikisi aynı olmalı.

Kullanım:
    python scripts/evaluate_holdout.py --model svm --params '{"C": 10, "gamma": 0.0005}' --dry-run
    python scripts/evaluate_holdout.py --model svm --params '{"C": 10, "gamma": 0.0005}'
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
from zeytingoz.data import load_split  # noqa: E402
from zeytingoz.inference import save_bundle  # noqa: E402
from zeytingoz.metrics import compute_metrics, per_class_report  # noqa: E402
from zeytingoz.models import CALIBRATION_METHODS, MODEL_LABELS, MODEL_NAMES, build_model, group_fit_params  # noqa: E402
from zeytingoz.objective import cv_folds  # noqa: E402
from zeytingoz.plotting import SEQUENTIAL_CMAP, TEXT, TEXT_2, legend, save, style_axes  # noqa: E402
from zeytingoz.analysis import load_search_results  # noqa: E402
from zeytingoz.utils import set_seed  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (plotting Agg arka ucunu ayarladıktan sonra)

LOG_COLUMNS = ["timestamp", "model", "params", "calibration", "git_commit", "git_dirty", "split_file", "split_md5",
               "n_trainval", "n_test", "f1_macro", "forced", "dev_split"]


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
        for r in uses.itertuples()
    )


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
    parser.add_argument("--dry-run", action="store_true", help="Neyin çalışacağını göster; test setine dokunma")
    parser.add_argument("--force", action="store_true", help="Test daha önce kullanıldıysa yine de çalıştır")
    parser.add_argument("--no-bundle", action="store_true", help="Model paketini kaydetme")
    parser.add_argument("--calibration", choices=CALIBRATION_METHODS, default=None,
                        help="Olasılık kalibrasyonu (calibrate_threshold.py'nin seçtiği yöntem). "
                             "Verilmezse aramalardaki varsayılan (svm: Platt, cv=3).")
    parser.add_argument("--finetuned", type=Path, default=None,
                        help="Fine-tune seçildiyse: finetune.py --refit-trainval ağırlık dosyası (.pt)")
    parser.add_argument("--device", default="auto", help="--finetuned için cihaz")
    args = parser.parse_args(argv)

    dev = config.using_dev_split()
    finetune_meta = None
    if args.finetuned:
        if args.model or args.from_results or args.calibration:
            parser.error("--finetuned, --model / --from-results / --calibration ile birlikte kullanılmaz.")
        model_name, params, finetune_meta = finetuned_spec(args.finetuned, dev)
    elif args.from_results:
        if not dev:
            sys.exit("--from-results yalnızca geçici bölmede (ZEYTINGOZ_SPLITS_PATH) kullanılabilir. "
                     "Gerçek holdout testi model seçim kararından sonra açık --model ve --params ile yapılır.")
        model_name, params = best_from_results(args.results_dir or config.RESULTS_DIR / "smoke")
    elif args.model:
        model_name, params = args.model, dict(args.params or {})
    else:
        parser.error("--model (ve --params) verin; --from-results yalnızca geçici bölmede.")

    out_dir = config.output_dir("holdout")
    log_path = config.output_dir("holdout_log.csv")

    X_tr, y_tr, idx_tr = load_split("train")
    X_va, y_va, idx_va = load_split("val")
    X_te, y_te, idx_te = load_split("test")
    fit_md5 = set(idx_tr["md5"]) | set(idx_va["md5"])
    if fit_md5 & set(idx_te["md5"]):
        sys.exit("Test görüntüleri train/val ile kesişiyor; bölme dosyasını kontrol edin.")
    groups_fit = np.concatenate([idx_tr["group_id"].to_numpy(), idx_va["group_id"].to_numpy()])
    if set(groups_fit) & set(idx_te["group_id"]):
        sys.exit("Test grupları train/val ile kesişiyor; bölme dosyasını kontrol edin.")
    X_fit = np.concatenate([X_tr, X_va])
    y_fit = np.concatenate([y_tr, y_va])

    uses = previous_uses(log_path)
    if finetune_meta is None:
        calibration_note = calibration_check(args.calibration)
    else:
        calibration_note = ("NOT: çekimser kalma eşiği (calibrate_threshold.py) gömülü modeller içindir; "
                            "fine-tune seçilirse eşik fine-tune'un val olasılıklarından ayrıca seçilmeli.")
    print(f"{'GEÇİCİ bölme (rapora girmez)' if dev else 'GERÇEK bölme'}: {config.SPLITS_PATH}")
    label = "EfficientNet-B0 fine-tune" if finetune_meta else MODEL_LABELS.get(model_name, model_name)
    print(f"Model: {label} ({model_name}) | parametreler: {params}")
    print(f"Eğitim (train+val): {len(y_fit)} görüntü {np.bincount(y_fit, minlength=3).tolist()} | "
          f"test: {len(y_te)} görüntü {np.bincount(y_te, minlength=3).tolist()}  (sınıf sırası {config.CLASSES})")
    print(f"Kalibrasyon: {'yok (softmax, fine-tune)' if finetune_meta else args.calibration or 'varsayılan (aramalardaki gibi)'}")
    if calibration_note:
        print(calibration_note)
    print(f"Çıktılar: {out_dir} | log: {log_path}")
    if len(uses):
        print(f"Test seti daha önce {len(uses)} kez kullanıldı:\n{describe_uses(uses)}")

    if args.dry_run:
        print("Kuru çalıştırma: model eğitilmedi, test seti değerlendirilmedi, log'a yazılmadı.")
        return None

    already_used = out_dir.exists() or len(uses) > 0
    if already_used and not args.force:
        sys.exit(f"Test seti zaten kullanılmış ({len(uses)} kayıt, klasör {'var' if out_dir.exists() else 'yok'}). "
                 "Bilerek tekrar çalıştırmak için --force verin; bu da log'a yazılır.")

    set_seed(config.SEED)
    pipeline, start = None, time.perf_counter()
    if finetune_meta is not None:
        proba = predict_finetuned(args.finetuned, idx_te, args.device)  # TEST SETİNİN TEK KULLANIMI
    else:
        cv_kwargs = {} if model_name == "svm" else {"calibration_cv": cv_folds(y_fit, groups_fit)}
        pipeline = build_model(model_name, dict(params), calibration=args.calibration, **cv_kwargs)
        pipeline.fit(X_fit, y_fit, **group_fit_params(pipeline, groups_fit))
        proba = pipeline.predict_proba(X_te)  # TEST SETİNİN TEK KULLANIMI
    fit_seconds = time.perf_counter() - start
    y_pred = proba.argmax(axis=1)  # sınıf sırası = label_id (0, 1, 2)
    metrics = compute_metrics(y_te, y_pred, proba)

    if out_dir.exists():  # --force: önceki çıktılar silinmez, kenara alınır
        out_dir.rename(out_dir.with_name(f"holdout_prev_{datetime.now():%Y%m%d_%H%M%S}"))
    out_dir.mkdir(parents=True)

    calibration_label = "none (softmax)" if finetune_meta else args.calibration or "default"
    commit, dirty = git_state()
    timestamp = datetime.now().isoformat(timespec="seconds")
    report = {
        "timestamp": timestamp, "model": model_name, "params": params, "dev_split": dev,
        "calibration": calibration_label,
        "split_file": str(config.SPLITS_PATH), "split_md5": file_md5(config.SPLITS_PATH),
        "git_commit": commit, "git_dirty": dirty, "n_trainval": int(len(y_fit)), "n_test": int(len(y_te)),
        "fit_seconds": round(fit_seconds, 2), "metrics": metrics, "per_class": per_class_report(y_te, y_pred),
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    preds = idx_te[["md5", "path"]].copy()
    preds["y_true"], preds["y_pred"] = y_te, y_pred
    preds["true_label"] = [config.CLASSES[i] for i in y_te]
    preds["pred_label"] = [config.CLASSES[i] for i in y_pred]
    for i, cls in enumerate(config.CLASSES):
        preds[f"proba_{cls}"] = proba[:, i]
    preds["confidence"] = proba.max(axis=1)
    preds.to_csv(out_dir / "test_predictions.csv", index=False)

    plot_confusion(y_te, y_pred, out_dir / "confusion_matrix.png")
    plot_roc(y_te, proba, out_dir / "roc_curves.png")

    row = {"timestamp": timestamp, "model": model_name, "params": json.dumps(params, sort_keys=True),
           "calibration": calibration_label,
           "git_commit": commit, "git_dirty": dirty, "split_file": str(config.SPLITS_PATH),
           "split_md5": report["split_md5"], "n_trainval": len(y_fit), "n_test": len(y_te),
           "f1_macro": round(metrics["f1_macro"], 6), "forced": already_used, "dev_split": dev}
    pd.concat([uses, pd.DataFrame([row])], ignore_index=True)[LOG_COLUMNS].to_csv(log_path, index=False)

    if pipeline is None:
        print("Fine-tune modeli: uygulama paketi (Predictor) gömülü modeller içindir; paket üretilmedi.")
    elif not args.no_bundle:
        name = f"dev_holdout_{model_name}.joblib" if dev else f"final_{model_name}.joblib"
        save_bundle(config.MODELS_DIR / name, pipeline, model_name, params,
                    purpose="dev" if dev else "final", trained_on="train+val", n_samples=len(y_fit))
        print(f"Model paketi: {config.MODELS_DIR / name}")

    print(f"Test macro-F1: {metrics['f1_macro']:.4f} | doğruluk: {metrics['accuracy']:.4f} | "
          f"özgüllük: {metrics['specificity_macro']:.4f} | ROC-AUC: {metrics['roc_auc_ovr']:.4f}")
    print(f"Yazıldı: {out_dir} ve {log_path}")
    return report


if __name__ == "__main__":
    main()
