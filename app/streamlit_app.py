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

import streamlit as st
from PIL import Image

try:
    import zeytingoz  # noqa: F401  (yerelde `pip install -e .` ile kurulu)
except ModuleNotFoundError:  # Streamlit Community Cloud: paket kurulmaz, kaynak klasöründen yüklenir
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zeytingoz import config
from zeytingoz.inference import Predictor, default_model_source, is_uncertain, top_k
from zeytingoz.models import MODEL_LABELS
from zeytingoz.results import best_so_far, load_search_results, summarize_best

APP_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = APP_DIR / "examples"
RECOMMENDATIONS_PATH = APP_DIR / "recommendations.json"
MODEL_CARD_PATH = APP_DIR / "model_card.md"
UPLOAD_TYPES = ["jpg", "jpeg", "png", "webp", "bmp"]
METHOD_LABELS = {"grid": "Grid", "random": "Random", "bayes": "Bayes (TPE)"}

st.set_page_config(page_title="ZeytinGöz", page_icon="🫒", layout="wide")


# --- Yardımcılar ------------------------------------------------------------
def pct(p: float) -> str:
    """0.9234 -> '%92,3' (Türkçe yazım)."""
    return f"%{p * 100:.1f}".replace(".", ",")


def github_token() -> str | None:
    """Gizli repodaki Release için token: Streamlit secrets (deploy) ya da GITHUB_TOKEN ortam değişkeni."""
    try:
        return st.secrets.get(config.GITHUB_TOKEN_KEY)
    except Exception:  # secrets.toml hiç yoksa Streamlit hata fırlatır
        return None


@st.cache_resource(show_spinner="Model yükleniyor...")
def get_predictor(source: str) -> Predictor:
    # Token önbellek anahtarına girmesin diye burada okunur.
    return Predictor.load(source, token=github_token())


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
        st.success(f"### {result['label_tr']}", icon="🫒")
    st.metric("Güven skoru", pct(result["confidence"]))

    st.markdown("**Sınıf olasılıkları**")
    for cls in config.CLASSES:
        p = result["probabilities"][cls]
        st.progress(p, text=f"{config.CLASS_LABELS_TR[cls]} — {pct(p)}")
    if config.CALIBRATION_JSON.exists():
        source = "Eşik doğrulama bölmesinden önceden belirlenen kuralla seçildi."
    else:
        source = "Bu eşik geçicidir; kalibrasyondan sonra doğrulama bölmesinden seçilecek."
    st.caption(f"Güven {pct(config.ABSTAIN_THRESHOLD)} altındaysa uygulama çekimser kalır. {source}")


def render_recommendation(result: dict) -> None:
    st.markdown("#### 🌱 Bakım önerisi")
    if is_uncertain(result):
        st.info("Teşhis belirsiz olduğu için öneri gösterilmiyor. Daha net bir fotoğrafla tekrar deneyin.")
        return
    rec = load_recommendations().get(result["label"])
    if not rec:
        st.info("Bakım önerisi metinleri hazırlanıyor (`app/recommendations.json`).")
        return
    st.markdown(f"**{rec.get('title', result['label_tr'])}**")
    st.markdown("\n".join(f"- {item}" for item in rec.get("items", [])))
    if rec.get("sources"):
        st.caption("Kaynaklar: " + "; ".join(rec["sources"]))


def tab_diagnosis() -> None:
    st.info(
        "📸 **Yaprağı düz, açık renkli bir zemine koyun** (ör. beyaz kâğıt). Tek yaprak, gün "
        "ışığında, yaprak kadrajın çoğunu kaplayacak şekilde çekin.",
    )
    try:
        predictor = get_predictor(default_model_source())
    except Exception as exc:
        st.error(
            f"Model yüklenemedi: {exc}\n\nGeçici model için: `python scripts/train_dev_model.py`",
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
        st.image(data, caption=caption, width="stretch")

    with col_out:
        try:
            result = predictor.predict(data)
        except Image.DecompressionBombError:
            st.error("Görüntünün çözünürlüğü çok yüksek.")
            return
        except (OSError, SyntaxError, ValueError):
            st.error("Görüntü okunamadı; dosya bozuk olabilir. Başka bir fotoğraf deneyin.")
            return
        render_result(result)

        with st.expander("🔥 Grad-CAM — model yaprağın neresine bakıyor?"):
            st.info("Yakında: modelin karar verirken odaklandığı bölgeyi gösteren ısı haritası.")
        render_recommendation(result)
        st.caption("ZeytinGöz bir karar destek aracıdır; uzman görüşünün yerine geçmez.")


# --- Sekme 2: Model Karşılaştırma ve HPO Laboratuvarı ---------------------------
def tab_comparison() -> None:
    df = load_search_results(config.RESULTS_DIR)
    if df.empty:
        st.info(
            "Sonuçlar henüz yok. Hiperparametre aramaları bitince `results/grid_results.csv`, "
            "`random_results.csv` ve `bayes_results.csv` burada görünecek."
        )
        return

    st.subheader("En iyi skorlar (5 katlı gruplu CV, macro-F1)")
    mean, std = summarize_best(df)
    table = mean.map(pct).astype(str) + " ± " + std.map(lambda s: f"{s * 100:.1f}".replace(".", ","))
    table.index = [MODEL_LABELS.get(m, m) for m in table.index]
    table.columns = [METHOD_LABELS.get(c, c) for c in table.columns]
    st.dataframe(table, width="stretch")
    st.caption("Random ve Bayes: her seed'in en iyi skorunun ortalaması ± std. Grid tek seed'le koşar.")

    st.subheader("HPO Laboratuvarı")
    models = [m for m in MODEL_LABELS if m in set(df["model"])]
    model = st.selectbox("Model", models, format_func=lambda m: MODEL_LABELS[m])
    curve = best_so_far(df, model).rename(columns=METHOD_LABELS)
    st.line_chart(curve, x_label="Deneme sayısı", y_label="O ana kadarki en iyi macro-F1")
    st.caption("Grid'in eğrisi deneme sırasına bağlıdır; Random ve Bayes seed ortalamasıdır.")

    top = df[df["model"] == model].nlargest(10, "f1_macro_mean")
    st.markdown("**En iyi 10 deneme**")
    st.dataframe(
        top[["method", "seed", "trial", "params", "f1_macro_mean", "f1_macro_std", "fit_seconds"]],
        width="stretch",
        hide_index=True,
    )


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
