"""ZeytinGöz Streamlit arayüzü.

Çalıştırma (repo kökünden):
    streamlit run app/streamlit_app.py

Model paketi ZEYTINGOZ_MODEL ortam değişkeninden (yol veya URL) okunur; verilmezse
models/dev_logreg.joblib. Uygulama modeli doğrudan çağırır (API'ye gerek yok), böylece
Streamlit Community Cloud'a tek başına çıkabilir.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import streamlit as st
from PIL import Image

try:
    import zeytingoz  # noqa: F401  (yerelde `pip install -e .` ile kurulu)
except ModuleNotFoundError:  # Streamlit Community Cloud: paket kurulmaz, kaynak klasöründen yüklenir
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zeytingoz import config
from zeytingoz.image_validation import INVALID_IMAGE_MESSAGE, InvalidImage, validate_image_bytes
from zeytingoz.gradcam import ExplanationUnavailable, explain_gradcam, explain_occlusion, supports_gradcam
from zeytingoz.inference import Predictor, default_model_source, is_uncertain, top_k
from zeytingoz.models import MODEL_LABELS
from zeytingoz.ood import OODDetector
from zeytingoz.analysis import best_params, best_so_far, grid_note, load_search_results, summary_table
from zeytingoz.protocol import MANIFEST_NAME, METHODS
from zeytingoz.search import results_path

APP_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = APP_DIR / "examples"
RECOMMENDATIONS_PATH = APP_DIR / "recommendations.json"
MODEL_CARD_PATH = APP_DIR / "model_card.md"
UPLOAD_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]
METHOD_LABELS = {"grid": "Grid", "random": "Random", "bayes": "Bayes (TPE)"}
METHOD_COLORS = {"Grid": "#257de0", "Random": "#f47230", "Bayes (TPE)": "#00b894"}
GRID_PERMUTATIONS = 5
OOD_MESSAGE = "Görüntüde zeytin yaprağı algılanmadı. Yaprağı açık renkli düz bir zemine koyup tekrar çekin."

st.set_page_config(page_title="ZeytinGöz", page_icon="🫒", layout="wide")


# --- Yardımcılar ------------------------------------------------------------
def pct(p: float) -> str:
    """0.9234 -> '%92,3' (Türkçe yazım)."""
    return f"%{p * 100:.1f}".replace(".", ",")


def abstention_caption(threshold: float | None = None) -> str:
    """Çekimser kalma eşiğinin açıklaması: eşik ön kayıtlı dosyadan, testteki karşılığı holdout sonucundan."""
    threshold = config.ABSTAIN_THRESHOLD if threshold is None else threshold
    if not config.ABSTAIN_THRESHOLD_JSON.exists():
        return (f"Güven {pct(threshold)} altındaysa uygulama çekimser kalır. "
                "Bu eşik geçicidir; doğrulama bölmesinden seçilecek.")
    # Final eşik 0,57: "%57'nin". Eşik ön kayıtla sabit olduğundan ek sabit yazıldı.
    text = (f"Güven %{round(threshold * 100, 1):g}'nin altındaysa uygulama çekimser kalır "
            "(eşik doğrulama bölmesinde seçildi")
    if config.HOLDOUT_METRICS_JSON.exists():
        holdout = json.loads(config.HOLDOUT_METRICS_JSON.read_text(encoding="utf-8"))["preregistered"]
        if holdout["abstention_threshold"] == threshold:
            accuracy = holdout["metrics"]["abstention_accuracy_answered"]["estimate"]
            text += f"; testte cevap verilen görüntülerde doğruluk {pct(accuracy)}"
    return text + ")."


def github_token() -> str | None:
    """Gizli repodaki Release için token: Streamlit secrets (deploy) ya da GITHUB_TOKEN ortam değişkeni."""
    try:
        return st.secrets.get(config.GITHUB_TOKEN_KEY)
    except Exception:  # secrets.toml hiç yoksa Streamlit hata fırlatır
        return None


@st.cache_resource(show_spinner="Yaprak referans indeksi kuruluyor...")
def get_ood_detector() -> OODDetector:
    # Train embedding'leri + app/ood_threshold.json; açılışta bir kez kurulur, model paketinden bağımsız.
    return OODDetector.from_threshold_file()


@st.cache_resource(show_spinner="Model yükleniyor...")
def get_predictor(source: str) -> Predictor:
    # Token önbellek anahtarına girmesin diye burada okunur.
    return Predictor.load(source, token=github_token(), ood=get_ood_detector())


def score_text(score: float) -> str:
    return f"{score:.3f}".replace(".", ",")


@st.cache_data
def load_recommendations() -> dict:
    if RECOMMENDATIONS_PATH.exists():
        return json.loads(RECOMMENDATIONS_PATH.read_text(encoding="utf-8"))
    return {}


def example_files() -> list[Path]:
    return sorted(EXAMPLES_DIR.glob("*.jpg"))


def set_active(source: str) -> None:
    st.session_state["active"] = source


def next_example() -> None:
    files = example_files()
    st.session_state["example_idx"] = (st.session_state.get("example_idx", -1) + 1) % len(files)
    st.session_state["active"] = "example"


def selected_image() -> tuple[bytes, str] | None:
    """Kullanıcının en son seçtiği kaynaktaki görüntü: (bayt, açıklama)."""
    active = st.session_state.get("active")
    if active == "upload" and st.session_state.get("upload") is not None:
        f = st.session_state["upload"]
        return f.getvalue(), f.name
    if active == "camera" and st.session_state.get("camera") is not None:
        return st.session_state["camera"].getvalue(), "Kamera"
    if active == "example":
        files = example_files()
        path = files[st.session_state["example_idx"] % len(files)]
        true_tr = config.CLASS_LABELS_TR.get(path.stem, path.stem)
        return path.read_bytes(), f"Örnek görüntü — gerçek sınıf: {true_tr}"
    return None


# --- Sekme 1: Teşhis -----------------------------------------------------------
def render_ood_score(result: dict, predictor: Predictor) -> None:
    """Küçük, gri satır: OOD skoru ve eşiği."""
    st.caption(
        f"Yaprak benzerliği (OOD) skoru: {score_text(result['ood_score'])} — "
        f"eşik {score_text(predictor.ood.threshold)}; eşiğin üstü yaprak sayılmaz."
    )


def render_ood(result: dict, predictor: Predictor) -> None:
    """Dağılım dışı görüntü: teşhis ve olasılıklar gösterilmez."""
    st.warning(OOD_MESSAGE, icon="🚫")
    render_ood_score(result, predictor)


def render_result(result: dict) -> None:
    if is_uncertain(result):
        (c1, p1), (c2, p2) = top_k(result, 2)
        st.warning(
            f"**Emin değilim.** En olası iki sınıf: **{config.CLASS_LABELS_TR[c1]}** ({pct(p1)}) "
            f"ve **{config.CLASS_LABELS_TR[c2]}** ({pct(p2)}).\n\n"
            "Yaprağı düz, açık renkli bir zemine koyup tekrar çekin.",
            icon="🤔",
        )
    else:
        st.success(f"### Model tahmini · {result['label_tr']}", icon="🫒")
    st.metric("Güven skoru", pct(result["confidence"]))

    st.markdown("**Sınıf olasılıkları**")
    for cls in config.CLASSES:
        p = result["probabilities"][cls]
        st.progress(p, text=f"{config.CLASS_LABELS_TR[cls]} — {pct(p)}")
    st.caption(abstention_caption())


def render_recommendation(result: dict) -> None:
    if result.get("is_ood") is not False:
        return
    if is_uncertain(result):
        st.info("Tahmin belirsiz olduğu için öneri gösterilmiyor.")
        return
    rec = load_recommendations().get(result["label"])
    if not rec:
        st.info("Bakım önerisi metinleri hazırlanıyor (`app/recommendations.json`).")
        return
    st.markdown("#### 🌱 Bakım önerisi")
    st.markdown(f"**{rec.get('title', result['label_tr'])}**")
    st.markdown("\n".join(f"- {item}" for item in rec.get("items", [])))
    if rec.get("sources"):
        st.caption("Resmî kaynaklar · " + " · ".join(rec["sources"]))


def render_explanation(predictor: Predictor, data: bytes, result: dict) -> None:
    if result.get("is_ood") is not False or is_uncertain(result):
        return
    if supports_gradcam(predictor.pipeline):
        method, explain = "Grad-CAM", explain_gradcam
        description = "Seçilen sınıfın ham skoruna pozitif katkı"
    else:
        method, explain = "Örtme duyarlılığı", explain_occlusion
        description = "Bölgeler örtüldüğünde seçilen sınıfın olasılığındaki düşüş"
    if not st.button(f"{method} ısı haritasını göster"):
        return
    try:
        heatmap = explain(predictor, data, label=result["label"], is_ood=result["is_ood"])
    except ExplanationUnavailable as exc:
        st.info(str(exc))
    except (OSError, ValueError, RuntimeError):
        st.info(f"{method} hesabı bu görüntü için tamamlanamadı.")
    else:
        if heatmap is not None:
            st.image(heatmap.overlay, caption=f"{method} · {description}", width="stretch")


def render_prediction(predictor: Predictor, data: bytes, result: dict) -> None:
    is_ood = result.get("is_ood")
    if is_ood is True:
        render_ood(result, predictor)
        return
    if is_ood is not False:
        st.warning("Yaprak benzerliği kontrolü tamamlanamadı. Görüntüyü yeniden deneyin.")
        return

    render_result(result)
    render_ood_score(result, predictor)
    render_explanation(predictor, data, result)
    render_recommendation(result)
    st.caption("ZeytinGöz bir karar destek aracıdır; uzman görüşünün yerine geçmez.")


def tab_diagnosis() -> None:
    st.info(
        "📸 **Yaprağı düz, açık renkli bir zemine koyun** (ör. beyaz kâğıt). Tek yaprak, gün "
        "ışığında, yaprak kadrajın çoğunu kaplayacak şekilde çekin.",
    )
    try:
        predictor = get_predictor(default_model_source())
    except Exception as exc:
        st.error(
            f"Model yüklenemedi: {exc}\n\nFinal paket `{config.model_release_url()}` adresinden indirilir "
            f"(gizli repo: `{config.GITHUB_TOKEN_KEY}` gerekir).",
        )
        return
    if predictor.is_dev:
        st.warning(
            "Geçici **geliştirme modeli** kullanılıyor (test verisini de gördü). "
            "Sonuçlar yalnızca arayüz denemesi içindir.",
            icon="🧪",
        )

    col_in, col_out = st.columns(2, gap="large")
    with col_in:
        st.file_uploader(
            "Fotoğraf yükleyin",
            type=UPLOAD_TYPES,
            key="upload",
            on_change=set_active,
            args=("upload",),
            max_upload_size=config.MAX_UPLOAD_MB,
        )
        if st.toggle("Kamerayı aç", key="camera_on"):
            st.camera_input("Fotoğraf çekin", key="camera", on_change=set_active, args=("camera",))
        st.button("🍃 Örnek görüntüyle dene", on_click=next_example, disabled=not example_files())

        chosen = selected_image()
        if chosen is None:
            st.caption("Bir fotoğraf yükleyin, kamerayla çekin ya da örnek görüntüyü deneyin.")
            return
        data, caption = chosen
        # Görüntü ekrana ve modele verilmeden önce doğrulanır: bozuk, kesik, boş, desteklenmeyen
        # ya da 40 MP'den büyük dosyada yalnızca hata gösterilir (teşhis, Grad-CAM, OOD yok).
        try:
            validate_image_bytes(data)
        except InvalidImage as exc:
            st.error(exc.message)
            st.caption(f"Ayrıntı: {exc.detail}")
            return
        st.image(data, caption=caption, width="stretch")

    with col_out:
        try:
            result = predictor.predict(data)
        except (Image.DecompressionBombError, OSError, SyntaxError, ValueError):
            # Doğrulamadan geçen ama modelin okuyamadığı nadir dosyalar için son savunma hattı.
            st.error(INVALID_IMAGE_MESSAGE)
            return
        render_prediction(predictor, data, result)


# --- Sekme 2: Model Karşılaştırma ve HPO Laboratuvarı ---------------------------
def _results_sources() -> dict[str, Path]:
    """Sonuç CSV'si olan klasörler: gerçek sonuçlar ve (varsa) smoke denemesi."""
    candidates = {"Gerçek sonuçlar (results/hpo/)": config.RESULTS_DIR / "hpo",
                  "Smoke denemesi (results/smoke/) — rapora girmez": config.RESULTS_DIR / "smoke"}
    return {label: root for label, root in candidates.items()
            if any((root / method / MANIFEST_NAME).exists() or results_path(method, root / method).exists()
                   for method in METHODS)}


def _method_scale(methods: list[str]) -> alt.Scale:
    return alt.Scale(domain=methods, range=[METHOD_COLORS.get(m, "#999999") for m in methods])


def tab_comparison() -> None:
    sources = _results_sources()
    if not sources:
        st.info(
            "Sonuçlar henüz yok. Arama tamamlanınca `results/hpo/` içindeki yöntem sonuçları burada görünecek."
        )
        return
    source = st.radio("Veri", list(sources), horizontal=True, key="hpo_source")
    if "smoke" in str(sources[source]):
        st.warning("**DENEME verisi** (geçici bölme, kısa arama). Bu sayılar rapora girmez.", icon="🧪")
    try:
        df = load_search_results(sources[source])
    except ValueError as exc:
        st.error(str(exc))
        return
    if df.attrs["warnings"]:
        with st.expander("Sonuç kontrolü ve ortam uyarıları"):
            for warning in df.attrs["warnings"]:
                st.text(warning)
    if df.empty:
        st.info("Doğrulanmış tamamlanmış deneme bulunamadı.")
        return

    # --- Özet tablo: tüm modeller ---------------------------------------------------
    st.subheader("En iyi skorlar (5 katlı gruplu CV, macro-F1)")
    summary = summary_table(df, grid_permutations=GRID_PERMUTATIONS)
    cell = summary.assign(
        value=lambda d: [f"{pct(m)} ± {s * 100:.1f}".replace(".", ",") for m, s in zip(d.best_mean, d.best_std)]
    )
    table = cell.pivot(index="model", columns="method", values="value")
    table = table[[m for m in METHOD_LABELS if m in table.columns]]
    table.index = [MODEL_LABELS.get(m, m) for m in table.index]
    table.columns = [METHOD_LABELS.get(c, c) for c in table.columns]
    st.dataframe(table, width="stretch")
    st.caption("Random ve Bayes: her seed'in en iyi skorunun ortalaması ± std. Grid tek koşudur (std 0).")

    # --- HPO Laboratuvarı: seçili model ---------------------------------------------
    st.subheader("HPO Laboratuvarı")
    models = [m for m in MODEL_LABELS if m in set(df["model"])]
    col1, col2 = st.columns([1, 2])
    model = col1.selectbox("Model", models, format_func=lambda m: MODEL_LABELS[m], key="hpo_model")
    available = [METHOD_LABELS[m] for m in METHOD_LABELS if m in set(df.loc[df["model"] == model, "method"])]
    chosen = col2.multiselect("Yöntemler", available, default=available, key="hpo_methods")
    if not chosen:
        st.info("En az bir yöntem seçin.")
        return

    curve = best_so_far(df, model, grid_permutations=GRID_PERMUTATIONS)
    curve["Yöntem"] = curve["method"].map(METHOD_LABELS)
    curve = curve[curve["Yöntem"].isin(chosen)].assign(alt_=lambda d: d["mean"] - d["std"],
                                                       ust=lambda d: d["mean"] + d["std"])
    scale = _method_scale(chosen)
    base = alt.Chart(curve).encode(x=alt.X("trial:Q", title="Deneme sayısı", axis=alt.Axis(tickMinStep=1)))
    band = base.mark_area(opacity=0.15).encode(y=alt.Y("alt_:Q", title="O ana kadarki en iyi macro-F1",
                                                       scale=alt.Scale(zero=False)),
                                               y2="ust:Q", color=alt.Color("Yöntem:N", scale=scale))
    line = base.mark_line(point=True).encode(
        y="mean:Q", color=alt.Color("Yöntem:N", scale=scale),
        tooltip=["Yöntem", alt.Tooltip("trial:Q", title="Deneme"), alt.Tooltip("mean:Q", title="Ortalama", format=".4f"),
                 alt.Tooltip("std:Q", title="Std", format=".4f"), alt.Tooltip("n_runs:Q", title="Koşu")],
    )
    st.altair_chart((band + line).properties(height=340), width="stretch")
    st.caption(
        "Çizgi: koşuların ortalaması, bant: ± std. Random ve Bayes'te koşular 5 seed'dir. "
        + grid_note(GRID_PERMUTATIONS)
    )

    # --- Süre karşılaştırması --------------------------------------------------------
    st.markdown("**Süre karşılaştırması** (koşu başına toplam eğitim süresi, seed ortalaması)")
    times = summary.assign(Yöntem=summary["method"].map(METHOD_LABELS),
                           Model=summary["model"].map(lambda m: MODEL_LABELS.get(m, m)))
    times = times[times["Yöntem"].isin(chosen)]
    bars = alt.Chart(times).mark_bar().encode(
        x=alt.X("Model:N", title=None, sort=[MODEL_LABELS[m] for m in models]),
        xOffset="Yöntem:N",
        y=alt.Y("fit_seconds:Q", title="Eğitim süresi (sn)"),
        color=alt.Color("Yöntem:N", scale=scale),
        tooltip=["Model", "Yöntem", alt.Tooltip("fit_seconds:Q", title="Eğitim (sn)", format=".1f"),
                 alt.Tooltip("wall_seconds:Q", title="Duvar saati (sn)", format=".1f"),
                 alt.Tooltip("n_trials:Q", title="Deneme / koşu")],
    )
    st.altair_chart(bars.properties(height=280), width="stretch")

    # --- En iyi parametreler -----------------------------------------------------------
    st.markdown(f"**En iyi parametreler — {MODEL_LABELS[model]}**")
    bp = best_params(df, model)
    bp = bp[bp["method"].map(METHOD_LABELS).isin(chosen)]
    sel = summary[summary["model"] == model].set_index("method")
    bp = bp.assign(
        Yöntem=bp["method"].map(METHOD_LABELS),
        **{"Macro-F1": bp["f1_macro_mean"].map(lambda v: f"{v:.4f}".replace(".", ",")),
           "En iyiye ulaşılan deneme (ort.)": bp["method"].map(sel["trials_to_best"]).round(1)},
    )
    st.dataframe(bp[["Yöntem", "Macro-F1", "params", "seed", "trial", "En iyiye ulaşılan deneme (ort.)"]]
                 .rename(columns={"params": "Parametreler", "seed": "Seed", "trial": "Deneme"}),
                 width="stretch", hide_index=True)


# --- Sekme 3: Model Kartı ------------------------------------------------------------
def tab_model_card() -> None:
    if MODEL_CARD_PATH.exists():
        st.markdown(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    else:
        st.info("Model kartı henüz yazılmadı (`app/model_card.md`).")

    try:
        predictor = get_predictor(default_model_source())
    except Exception:
        return
    with st.expander("Yüklü model paketi"):
        st.json(
            {
                "kaynak": predictor.source,
                "model": predictor.model_name,
                "hiperparametreler": predictor.params,
                **predictor.meta,
            }
        )


# --- Sayfa ---------------------------------------------------------------------------
st.title("🫒 ZeytinGöz")
st.caption("Zeytin yaprağı fotoğrafından hastalık teşhisi: sağlıklı, Aculus olearius, halkalı leke.")

t1, t2, t3 = st.tabs(["Teşhis", "Model Karşılaştırma ve HPO Laboratuvarı", "Model Kartı"])
with t1:
    tab_diagnosis()
with t2:
    tab_comparison()
with t3:
    tab_model_card()
