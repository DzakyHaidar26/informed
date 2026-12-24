import re
import html
import io
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).parent
MODEL_DIR = APP_DIR / "model_sentimen_neobank"
SAMPLE_FILE = APP_DIR / "sample_demo_50_ulasan.csv"
EVAL_FILE = MODEL_DIR / "laporan_evaluasi.txt"
MAX_LENGTH = 128
BATCH_SIZE = 32
LOW_CONFIDENCE = 70.0  # persen; di bawah ini prediksi dianggap ragu-ragu

LABELS = {0: "Negatif", 1: "Positif"}
# Pasangan diverging biru <-> merah, divalidasi untuk permukaan gelap.
COLOR = {"Positif": "#338ced", "Negatif": "#eb6263"}
INK = {"primary": "#e8eaee", "secondary": "#9c9c9c", "grid": "#262b35", "axis": "#474747"}
SURFACE = "#161a22"

EXAMPLES = {
    "Positif": "Aplikasinya mudah digunakan, transfer cepat dan gratis biaya admin. Mantap!",
    "Negatif": "Aplikasi error terus, saldo terpotong tapi transfer gagal. CS lambat merespon.",
    "Campuran":"Fiturnya lengkap sih, tapi verifikasi KTP susah banget dan sering gagal.",
}

st.set_page_config(
    page_title="Analisis Sentimen Indonesia",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Gaya (CSS)
# ---------------------------------------------------------------------------
st.markdown(
    f"""
<style>
.block-container {{ padding-top: 3.5rem; padding-bottom: 3rem; max-width: 1280px; }}
footer {{ visibility: hidden; }}

.hero {{
    padding: 1.6rem 1.8rem;
    border-radius: 16px;
    border: 1px solid rgba(255,255,255,0.08);
    background:
        radial-gradient(1200px 200px at 0% 0%, rgba(51,140,237,0.20), transparent 60%),
        radial-gradient(800px 200px at 100% 100%, rgba(235,98,99,0.12), transparent 60%),
        {SURFACE};
    margin-bottom: 1.2rem;
}}
.hero h1 {{ font-size: 2rem; font-weight: 700; margin: 0 0 .25rem 0; padding: 0; color: {INK['primary']}; }}
.hero p {{ color: {INK['secondary']}; margin: 0 0 .9rem 0; font-size: 1rem; }}
.badge {{
    display: inline-block; padding: .22rem .7rem; margin: 0 .4rem .3rem 0;
    border-radius: 999px; font-size: .8rem; color: {INK['primary']};
    background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.10);
}}

.stat-card {{
    padding: 1rem 1.1rem; border-radius: 12px; background: {SURFACE};
    border: 1px solid rgba(255,255,255,0.08); height: 100%;
}}
.stat-card .label {{ color: {INK['secondary']}; font-size: .82rem; margin-bottom: .3rem; }}
.stat-card .value {{ color: {INK['primary']}; font-size: 1.8rem; font-weight: 700; line-height: 1.1; }}
.stat-card .sub {{ color: {INK['secondary']}; font-size: .82rem; margin-top: .25rem; }}
.dot {{ display: inline-block; width: .65rem; height: .65rem; border-radius: 50%; margin-right: .4rem; vertical-align: middle; }}

.result-card {{
    padding: 1.3rem 1.4rem; border-radius: 14px; background: {SURFACE};
    border: 1px solid rgba(255,255,255,0.08);
}}
.pill {{
    display: inline-block; padding: .35rem .95rem; border-radius: 999px;
    font-weight: 700; font-size: 1.05rem; color: #ffffff;
}}
.result-head {{ display: flex; align-items: center; justify-content: space-between; gap: 1rem; flex-wrap: wrap; }}
.conf {{ text-align: right; }}
.conf .num {{ font-size: 2rem; font-weight: 700; color: {INK['primary']}; line-height: 1; }}
.conf .cap {{ font-size: .8rem; color: {INK['secondary']}; }}
.prob-row {{ margin-top: 1rem; }}
.prob-row .meta {{ display: flex; justify-content: space-between; font-size: .9rem; color: {INK['primary']}; margin-bottom: .35rem; }}
.prob-track {{ height: 10px; border-radius: 5px; background: rgba(255,255,255,0.07); overflow: hidden; }}
.prob-fill {{ height: 100%; border-radius: 5px; }}
.quote {{
    margin-top: 1rem; padding: .7rem .9rem; border-radius: 8px;
    background: rgba(255,255,255,0.04); color: {INK['secondary']}; font-size: .9rem;
    border-left: 3px solid rgba(255,255,255,0.15);
}}
.note {{ margin-top: .9rem; font-size: .85rem; color: {INK['secondary']}; }}

.empty-state {{
    text-align: center; padding: 3rem 1rem; border-radius: 14px;
    border: 1px dashed rgba(255,255,255,0.15); color: {INK['secondary']};
}}
.empty-state h4 {{ color: {INK['primary']}; margin: 0 0 .3rem 0; }}

.section-title {{ font-size: 1.05rem; font-weight: 600; color: {INK['primary']}; margin: 1.4rem 0 .5rem 0; }}
.step {{ display: flex; gap: .6rem; margin-bottom: .55rem; font-size: .9rem; color: {INK['secondary']}; }}
.step b {{ color: {INK['primary']}; }}
.step .n {{
    flex: 0 0 1.4rem; height: 1.4rem; border-radius: 50%; text-align: center; line-height: 1.4rem;
    font-size: .75rem; font-weight: 700; background: rgba(51,140,237,0.2); color: #9dc8f7;
}}

.stTabs [data-baseweb="tab-list"] {{ gap: .4rem; }}
.stTabs [data-baseweb="tab"] {{ padding: .5rem 1rem; border-radius: 8px 8px 0 0; }}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Utilitas
# ---------------------------------------------------------------------------
def clean_text(text):
    """Harus identik dengan preprocessing saat training."""
    if pd.isna(text):
        return ""
    text = html.unescape(str(text))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource(show_spinner="Memuat model IndoBERT...")
def load_model():
    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            "Folder model_sentimen_neobank belum ditemukan. "
            "Latih model di Google Colab, lalu ekstrak ZIP model ke folder aplikasi."
        )
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR), local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device


@st.cache_data(show_spinner=False)
def load_eval_metrics():
    """Ambil akurasi & macro F1 dari laporan evaluasi training (jika ada)."""
    try:
        report = EVAL_FILE.read_text(encoding="utf-8")
    except OSError:
        return None
    acc = re.search(r"accuracy\s+([\d.]+)", report)
    f1 = re.search(r"macro avg\s+[\d.]+\s+[\d.]+\s+([\d.]+)", report)
    support = re.search(r"accuracy\s+[\d.]+\s+(\d+)", report)
    return {
        "accuracy": float(acc.group(1)) if acc else None,
        "f1": float(f1.group(1)) if f1 else None,
        "support": int(support.group(1)) if support else None,
    }


def predict_cleaned(cleaned, tokenizer, model, device, on_progress=None):
    """Prediksi teks yang sudah dibersihkan. Diurutkan per panjang agar padding minimal."""
    n = len(cleaned)
    probs = np.zeros((n, 2), dtype=np.float32)
    order = np.argsort([len(t) for t in cleaned], kind="stable")

    for start in range(0, n, BATCH_SIZE):
        idx = order[start:start + BATCH_SIZE]
        batch = [cleaned[i] for i in idx]
        encoded = tokenizer(batch, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            p = torch.softmax(model(**encoded).logits, dim=1).cpu().numpy()
        probs[idx] = p
        if on_progress:
            on_progress(min(start + BATCH_SIZE, n), n)

    labels = [LABELS[int(i)] for i in probs.argmax(axis=1)]
    return labels, probs


@st.cache_data(show_spinner="Membaca file...")
def read_file(name, data):
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        try:
            return {"Data": pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")}
        except UnicodeDecodeError:
            return {"Data": pd.read_csv(io.BytesIO(data), encoding="latin-1")}
    if suffix == ".xlsx":
        return pd.read_excel(io.BytesIO(data), sheet_name=None)
    raise ValueError("Format file tidak didukung. Gunakan CSV atau Excel .xlsx.")


def guess_text_column(df):
    """Tebak kolom teks: kolom bertipe teks dengan rata-rata panjang terpanjang."""
    best, best_len = 0, -1.0
    for i, col in enumerate(df.columns):
        if df[col].dtype == object:
            avg = df[col].dropna().astype(str).str.len().mean()
            if pd.notna(avg) and avg > best_len:
                best, best_len = i, avg
    return best


def to_excel_bytes(df):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Hasil Prediksi")
    return buffer.getvalue()


def stat_card(label, value, sub="", color=None):
    dot = f'<span class="dot" style="background:{color}"></span>' if color else ""
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    return f'<div class="stat-card"><div class="label">{dot}{label}</div><div class="value">{value}</div>{sub_html}</div>'


def empty_state(title, text):
    st.markdown(
        f'<div class="empty-state"><h4>{title}</h4><div>{text}</div></div>',
        unsafe_allow_html=True,
    )


def style_fig(fig, height=320):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK["secondary"], size=13),
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
        hoverlabel=dict(bgcolor="#222733", bordercolor="#333a47", font=dict(color=INK["primary"])),
        title=dict(font=dict(color=INK["primary"], size=15), x=0, xanchor="left"),
    )
    fig.update_xaxes(gridcolor=INK["grid"], linecolor=INK["axis"], zeroline=False)
    fig.update_yaxes(gridcolor=INK["grid"], linecolor=INK["axis"], zeroline=False)
    return fig


def show_wordcloud(texts, sentiment):
    corpus = " ".join(t for t in (clean_text(x) for x in texts) if t)
    if not corpus.strip():
        st.caption(f"Tidak ada teks untuk WordCloud {sentiment}.")
        return

    # Stopword hanya untuk visualisasi; kata negasi (tidak, bukan, belum) tetap dipertahankan.
    stopwords_id = set(STOPWORDS).union({
        "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "saya", "aku",
        "kamu", "kami", "kita", "ada", "atau", "karena", "tapi", "pada", "dalam", "nya",
        "aja", "sih", "lah", "dong", "min", "bang", "kak", "yg", "ga", "gak", "udah", "jadi",
    })
    ramp = {
        "Positif": ["#338ced", "#519ced", "#6aabf1", "#84b9f3", "#9dc8f7"],
        "Negatif": ["#eb6263", "#ef7a7b", "#f29394", "#f5abab", "#d94a4b"],
    }[sentiment]

    try:
        wc = WordCloud(
            width=900, height=420, mode="RGBA", background_color=None,
            stopwords=stopwords_id, collocations=False, max_words=120,
            color_func=lambda *a, **k: random.choice(ramp), random_state=42,
        ).generate(corpus)
    except ValueError:
        st.caption(f"Kata yang tersedia belum cukup untuk membuat WordCloud {sentiment}.")
        return

    fig, ax = plt.subplots(figsize=(9, 4.2))
    fig.patch.set_alpha(0)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig, use_container_width=True, transparent=True)
    plt.close(fig)


def set_example(text):
    st.session_state["input_text"] = text


# ---------------------------------------------------------------------------
# Muat model
# ---------------------------------------------------------------------------
metrics = load_eval_metrics()

try:
    tokenizer, model, device = load_model()
except Exception as e:
    st.error(f"Model belum siap: {e}")
    st.info(
        "Langkah berikutnya: jalankan train_model.py di Google Colab, "
        "unduh model_sentimen_neobank.zip, lalu ekstrak folder modelnya di samping file app.py."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Tentang Model")
    st.success(f"Model aktif · {str(device).upper()}")

    if metrics and metrics["accuracy"] is not None:
        c1, c2 = st.columns(2)
        c1.metric("Akurasi", f"{metrics['accuracy'] * 100:.0f}%")
        if metrics["f1"] is not None:
            c2.metric("Macro F1", f"{metrics['f1']:.2f}")
        if metrics["support"]:
            st.caption(f"Dievaluasi pada {metrics['support']:,} ulasan data uji.".replace(",", "."))

    st.markdown(
        f"""
<div style="font-size:.9rem;color:{INK['secondary']};margin:.4rem 0 1rem 0">
<span class="dot" style="background:{COLOR['Positif']}"></span>Positif &nbsp;
<span class="dot" style="background:{COLOR['Negatif']}"></span>Negatif
<br>Arsitektur: IndoBERT (fine-tuned)<br>Data latih: ulasan neobank bintang 1 &amp; 5
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("### Cara Pakai")
    st.markdown(
        """
<div class="step"><span class="n">1</span><span><b>Prediksi Teks</b> — coba satu kalimat.</span></div>
<div class="step"><span class="n">2</span><span><b>Batch Prediction</b> — unggah CSV/Excel berisi banyak ulasan.</span></div>
<div class="step"><span class="n">3</span><span><b>Dashboard</b> — lihat ringkasan, grafik, dan WordCloud.</span></div>
""",
        unsafe_allow_html=True,
    )

    if SAMPLE_FILE.exists():
        st.download_button(
            "Unduh contoh file CSV",
            data=SAMPLE_FILE.read_bytes(),
            file_name=SAMPLE_FILE.name,
            mime="text/csv",
            use_container_width=True,
        )

    st.caption(
        "Confidence adalah probabilitas softmax model, bukan jaminan kebenaran. "
        "Model dilatih pada domain neobank; akurasi bisa turun pada domain lain."
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
badges = ["IndoBERT", str(device).upper(), "Bahasa Indonesia"]
if metrics and metrics["accuracy"] is not None:
    badges.insert(1, f"Akurasi {metrics['accuracy'] * 100:.0f}%")

st.markdown(
    f"""
<div class="hero">
  <h1>Analisis Sentimen Bahasa Indonesia</h1>
  <p>Klasifikasikan ulasan dan komentar menjadi <b>positif</b> atau <b>negatif</b> secara instan,
  satu per satu maupun ribuan sekaligus.</p>
  {''.join(f'<span class="badge">{b}</span>' for b in badges)}
</div>
""",
    unsafe_allow_html=True,
)

tab_single, tab_batch, tab_dashboard = st.tabs(["Prediksi Teks", "Batch Prediction", "Dashboard"])

# ---------------------------------------------------------------------------
# Tab 1: Prediksi satu teks
# ---------------------------------------------------------------------------
with tab_single:
    left, right = st.columns([1.1, 1], gap="large")

    with left:
        st.markdown('<div class="section-title">Masukkan teks ulasan</div>', unsafe_allow_html=True)
        st.caption("Coba contoh:")
        ex_cols = st.columns(len(EXAMPLES))
        for col, (label, text) in zip(ex_cols, EXAMPLES.items()):
            col.button(label, on_click=set_example, args=(text,), use_container_width=True)

        input_text = st.text_area(
            "Teks ulasan",
            key="input_text",
            height=170,
            placeholder="Contoh: Aplikasi sangat bagus dan mudah digunakan.",
            label_visibility="collapsed",
        )
        st.caption(f"{len(input_text)} karakter · teks panjang dipotong otomatis ke {MAX_LENGTH} token")
        predict_clicked = st.button("Prediksi Sentimen", type="primary", use_container_width=True)

    with right:
        st.markdown('<div class="section-title">Hasil prediksi</div>', unsafe_allow_html=True)

        if predict_clicked:
            cleaned = clean_text(input_text)
            if not input_text.strip():
                st.warning("Teks belum diisi. Masukkan komentar terlebih dahulu.")
            elif not cleaned:
                st.warning("Teks hanya berisi emoji/simbol, tidak ada kata yang bisa dianalisis.")
            else:
                try:
                    with st.spinner("Menganalisis..."):
                        labels, probs = predict_cleaned([cleaned], tokenizer, model, device)
                    st.session_state["last_result"] = {
                        "text": input_text.strip(),
                        "label": labels[0],
                        "neg": float(probs[0][0]) * 100,
                        "pos": float(probs[0][1]) * 100,
                    }
                    history = st.session_state.setdefault("history", [])
                    history.insert(0, {
                        "Waktu": datetime.now().strftime("%H:%M:%S"),
                        "Teks": input_text.strip(),
                        "Sentimen": labels[0],
                        "Confidence (%)": round(max(probs[0]) * 100, 2),
                    })
                    del history[20:]
                except Exception as e:
                    st.error(f"Prediksi gagal: {e}")

        result = st.session_state.get("last_result")
        if result is None:
            empty_state("Belum ada prediksi", "Tulis teks atau pilih contoh, lalu klik <b>Prediksi Sentimen</b>.")
        else:
            label = result["label"]
            confidence = max(result["pos"], result["neg"])
            note = (
                f'<div class="note">Perhatian: model kurang yakin (confidence &lt; {LOW_CONFIDENCE:.0f}%). '
                "Sebaiknya ditinjau manual.</div>"
                if confidence < LOW_CONFIDENCE else
                '<div class="note">Confidence = probabilitas softmax model, bukan jaminan prediksi selalu benar.</div>'
            )
            snippet = html.escape(result["text"][:220] + ("…" if len(result["text"]) > 220 else ""))

            def prob_row(name, value):
                return (
                    f'<div class="prob-row"><div class="meta"><span><span class="dot" '
                    f'style="background:{COLOR[name]}"></span>{name}</span><span>{value:.2f}%</span></div>'
                    f'<div class="prob-track"><div class="prob-fill" '
                    f'style="width:{value:.2f}%;background:{COLOR[name]}"></div></div></div>'
                )

            st.markdown(
                f"""
<div class="result-card">
  <div class="result-head">
    <span class="pill" style="background:{COLOR[label]}">{label}</span>
    <div class="conf"><div class="num">{confidence:.1f}%</div><div class="cap">confidence</div></div>
  </div>
  {prob_row("Positif", result["pos"])}
  {prob_row("Negatif", result["neg"])}
  <div class="quote">“{snippet}”</div>
  {note}
</div>
""",
                unsafe_allow_html=True,
            )

    history = st.session_state.get("history")
    if history:
        with st.expander(f"Riwayat prediksi ({len(history)})"):
            st.dataframe(
                pd.DataFrame(history),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Teks": st.column_config.TextColumn(width="large"),
                    "Confidence (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                },
            )
            if st.button("Hapus riwayat"):
                st.session_state.pop("history", None)
                st.session_state.pop("last_result", None)
                st.rerun()

# ---------------------------------------------------------------------------
# Tab 2: Batch prediction
# ---------------------------------------------------------------------------
with tab_batch:
    st.markdown('<div class="section-title">1 · Pilih sumber data</div>', unsafe_allow_html=True)
    up_col, sample_col = st.columns([3, 1], vertical_alignment="center")
    with up_col:
        uploaded_file = st.file_uploader(
            "Unggah file CSV atau Excel (.xlsx) yang memiliki kolom teks ulasan",
            type=["csv", "xlsx"],
            key="batch_upload",
        )
    with sample_col:
        if SAMPLE_FILE.exists() and st.button(
            "Pakai data contoh", use_container_width=True, help="50 ulasan neobank (sample_demo_50_ulasan.csv)"
        ):
            st.session_state["use_sample"] = True

    source_name, file_bytes = None, None
    if uploaded_file is not None:
        source_name, file_bytes = uploaded_file.name, uploaded_file.getvalue()
        st.session_state["use_sample"] = False
    elif st.session_state.get("use_sample"):
        source_name, file_bytes = SAMPLE_FILE.name, SAMPLE_FILE.read_bytes()

    if file_bytes is None:
        empty_state(
            "Belum ada file",
            "Unggah CSV/Excel, atau klik <b>Pakai data contoh</b> untuk mencoba.",
        )
    else:
        try:
            sheets = read_file(source_name, file_bytes)
        except Exception as e:
            st.error(f"Gagal membaca file: {e}")
            sheets = {}

        if not sheets and file_bytes is not None:
            st.error("File tidak memiliki sheet atau data.")
        else:
            st.markdown('<div class="section-title">2 · Atur kolom</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                if len(sheets) > 1:
                    sheet = st.selectbox("Sheet Excel", options=list(sheets.keys()))
                else:
                    sheet = next(iter(sheets))
                    st.text_input("File", value=source_name, disabled=True)
            df_upload = sheets[sheet]

            if df_upload.empty or len(df_upload.columns) == 0:
                st.error("Sheet/file tidak memiliki baris data.")
            else:
                with c2:
                    text_col = st.selectbox(
                        "Kolom teks ulasan",
                        options=list(df_upload.columns),
                        index=guess_text_column(df_upload),
                        help="Dipilih otomatis: kolom teks dengan isi terpanjang.",
                    )

                cleaned_all = df_upload[text_col].map(clean_text)
                valid_mask = cleaned_all.ne("")
                n_valid, n_skip = int(valid_mask.sum()), int((~valid_mask).sum())

                m1, m2, m3 = st.columns(3)
                m1.markdown(stat_card("Total baris", f"{len(df_upload):,}".replace(",", ".")), unsafe_allow_html=True)
                m2.markdown(stat_card("Siap dianalisis", f"{n_valid:,}".replace(",", ".")), unsafe_allow_html=True)
                m3.markdown(
                    stat_card("Dilewati", f"{n_skip:,}".replace(",", "."), "kosong / hanya emoji atau simbol"),
                    unsafe_allow_html=True,
                )

                with st.expander("Pratinjau 5 baris pertama"):
                    st.dataframe(df_upload.head(5), use_container_width=True, hide_index=True)

                st.markdown('<div class="section-title">3 · Jalankan analisis</div>', unsafe_allow_html=True)
                if n_valid == 0:
                    st.error("Kolom ini tidak berisi teks yang bisa dianalisis. Pilih kolom lain.")
                elif st.button(f"Analisis {n_valid:,} ulasan".replace(",", "."), type="primary", use_container_width=True):
                    valid_df = df_upload.loc[valid_mask].copy()
                    progress = st.progress(0.0, text="Memulai...")

                    def on_progress(done, total):
                        progress.progress(done / total, text=f"Memproses {done:,} dari {total:,} ulasan...".replace(",", "."))

                    try:
                        labels_all, probs_all = predict_cleaned(
                            cleaned_all.loc[valid_mask].tolist(), tokenizer, model, device, on_progress
                        )
                        valid_df["Prediksi Sentimen"] = labels_all
                        valid_df["Probabilitas Negatif (%)"] = np.round(probs_all[:, 0] * 100, 2)
                        valid_df["Probabilitas Positif (%)"] = np.round(probs_all[:, 1] * 100, 2)
                        valid_df["Confidence Score (%)"] = np.round(probs_all.max(axis=1) * 100, 2)

                        st.session_state["batch_results"] = valid_df
                        st.session_state["batch_text_col"] = text_col
                        st.session_state["batch_dropped"] = n_skip
                        st.session_state["batch_source"] = f"{source_name}" + (f" · {sheet}" if len(sheets) > 1 else "")
                        progress.empty()
                        st.toast("Analisis selesai. Lihat tab Dashboard untuk ringkasan.")
                    except Exception as e:
                        progress.empty()
                        st.error(f"Prediksi gagal: {e}")

    # ---- Hasil ----
    if "batch_results" in st.session_state:
        results = st.session_state["batch_results"]
        text_col = st.session_state["batch_text_col"]

        st.divider()
        st.markdown(
            f'<div class="section-title">Hasil prediksi · {html.escape(st.session_state.get("batch_source", ""))}</div>',
            unsafe_allow_html=True,
        )

        f1, f2, f3 = st.columns([1.6, 2, 1.2], vertical_alignment="bottom")
        with f1:
            sentiment_filter = st.radio("Filter sentimen", ["Semua", "Positif", "Negatif"], horizontal=True)
        with f2:
            query = st.text_input("Cari kata", placeholder="mis. transfer, error, saldo")
        with f3:
            low_first = st.toggle(
                "Paling ragu dulu",
                help="Urutkan dari confidence terendah. Berguna untuk meninjau prediksi yang meragukan.",
            )

        view = results
        if sentiment_filter != "Semua":
            view = view[view["Prediksi Sentimen"] == sentiment_filter]
        if query.strip():
            view = view[view[text_col].astype(str).str.contains(query.strip(), case=False, na=False, regex=False)]
        if low_first:
            view = view.sort_values("Confidence Score (%)")

        st.caption(f"Menampilkan {min(len(view), 500):,} dari {len(view):,} baris (maks. 500 ditampilkan).".replace(",", "."))
        st.dataframe(
            view.head(500),
            use_container_width=True,
            hide_index=True,
            height=420,
            column_config={
                text_col: st.column_config.TextColumn(width="large"),
                "Prediksi Sentimen": st.column_config.TextColumn("Sentimen", width="small"),
                "Probabilitas Negatif (%)": st.column_config.NumberColumn("P(Neg) %", format="%.2f", width="small"),
                "Probabilitas Positif (%)": st.column_config.NumberColumn("P(Pos) %", format="%.2f", width="small"),
                "Confidence Score (%)": st.column_config.ProgressColumn(
                    "Confidence", min_value=0, max_value=100, format="%.1f%%", width="medium"
                ),
            },
        )

        d1, d2, _ = st.columns([1, 1, 2])
        d1.download_button(
            "Download CSV",
            data=results.to_csv(index=False).encode("utf-8-sig"),
            file_name="hasil_prediksi_sentimen.csv",
            mime="text/csv",
            use_container_width=True,
        )
        d2.download_button(
            "Download Excel",
            data=to_excel_bytes(results),
            file_name="hasil_prediksi_sentimen.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

# ---------------------------------------------------------------------------
# Tab 3: Dashboard
# ---------------------------------------------------------------------------
with tab_dashboard:
    if "batch_results" not in st.session_state:
        empty_state(
            "Dashboard masih kosong",
            "Jalankan analisis di tab <b>Batch Prediction</b> terlebih dahulu. Dashboard akan terisi otomatis.",
        )
    else:
        results = st.session_state["batch_results"]
        text_col = st.session_state["batch_text_col"]
        dropped = st.session_state.get("batch_dropped", 0)

        counts = results["Prediksi Sentimen"].value_counts().reindex(["Positif", "Negatif"], fill_value=0)
        total = int(counts.sum())
        pos, neg = int(counts["Positif"]), int(counts["Negatif"])
        pos_pct, neg_pct = pos / total * 100, neg / total * 100
        avg_conf = results["Confidence Score (%)"].mean()
        n_low = int((results["Confidence Score (%)"] < LOW_CONFIDENCE).sum())

        st.caption(f"Sumber: {st.session_state.get('batch_source', '-')}")

        fmt = lambda n: f"{n:,}".replace(",", ".")
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(stat_card("Total dianalisis", fmt(total), f"{fmt(dropped)} baris dilewati" if dropped else "semua baris valid"), unsafe_allow_html=True)
        k2.markdown(stat_card("Positif", f"{pos_pct:.1f}%", f"{fmt(pos)} ulasan", COLOR["Positif"]), unsafe_allow_html=True)
        k3.markdown(stat_card("Negatif", f"{neg_pct:.1f}%", f"{fmt(neg)} ulasan", COLOR["Negatif"]), unsafe_allow_html=True)
        k4.markdown(stat_card("Rata-rata confidence", f"{avg_conf:.1f}%", f"{fmt(n_low)} prediksi &lt; {LOW_CONFIDENCE:.0f}%"), unsafe_allow_html=True)

        # Proporsi: satu batang bertumpuk 100% dengan label langsung.
        share = go.Figure()
        for name, value, n in [("Positif", pos_pct, pos), ("Negatif", neg_pct, neg)]:
            share.add_trace(go.Bar(
                x=[value], y=["Proporsi"], orientation="h", name=name,
                marker=dict(color=COLOR[name], line=dict(color=SURFACE, width=2)),
                text=[f"{name} {value:.1f}%" if value >= 8 else ""], textposition="inside",
                insidetextanchor="middle", textfont=dict(color="#ffffff", size=14),
                hovertemplate=f"<b>{name}</b><br>%{{x:.1f}}% · {fmt(n)} ulasan<extra></extra>",
            ))
        share.update_layout(barmode="stack", showlegend=False, title_text="Proporsi sentimen")
        share.update_xaxes(range=[0, 100], ticksuffix="%", showgrid=False)
        share.update_yaxes(visible=False)
        st.plotly_chart(style_fig(share, height=150), use_container_width=True, config={"displayModeBar": False})

        g1, g2 = st.columns(2, gap="large")
        with g1:
            bar = go.Figure(go.Bar(
                x=["Positif", "Negatif"], y=[pos, neg],
                marker=dict(color=[COLOR["Positif"], COLOR["Negatif"]], line=dict(color=SURFACE, width=2)),
                text=[fmt(pos), fmt(neg)], textposition="outside", textfont=dict(color=INK["primary"]),
                hovertemplate="<b>%{x}</b><br>%{y:,} ulasan<extra></extra>", width=0.5,
            ))
            bar.update_layout(title_text="Jumlah ulasan per sentimen", showlegend=False, barcornerradius=4)
            bar.update_yaxes(title_text="Jumlah ulasan", rangemode="tozero")
            bar.update_yaxes(range=[0, max(pos, neg) * 1.18 if total else 1])
            st.plotly_chart(style_fig(bar), use_container_width=True, config={"displayModeBar": False})

        with g2:
            hist = px.histogram(
                results, x="Confidence Score (%)", color="Prediksi Sentimen",
                color_discrete_map=COLOR, barmode="stack",
                category_orders={"Prediksi Sentimen": ["Positif", "Negatif"]},
            )
            hist.update_traces(
                xbins=dict(start=50, end=100.001, size=2.5),
                marker_line_color=SURFACE, marker_line_width=1,
                hovertemplate="Confidence %{x}%<br>%{y} ulasan<extra></extra>",
            )
            hist.update_layout(title_text="Sebaran confidence", bargap=0.05)
            hist.update_xaxes(title_text="Confidence (%)", range=[50, 100.5], ticksuffix="%")
            hist.update_yaxes(title_text="Jumlah ulasan")
            st.plotly_chart(style_fig(hist), use_container_width=True, config={"displayModeBar": False})

        st.markdown('<div class="section-title">Kata yang sering muncul</div>', unsafe_allow_html=True)
        w1, w2 = st.columns(2, gap="large")
        for col, name in [(w1, "Positif"), (w2, "Negatif")]:
            with col:
                with st.container(border=True):
                    st.markdown(
                        f'<span class="dot" style="background:{COLOR[name]}"></span><b>Ulasan {name}</b>',
                        unsafe_allow_html=True,
                    )
                    show_wordcloud(results.loc[results["Prediksi Sentimen"] == name, text_col].astype(str).tolist(), name)

        st.markdown('<div class="section-title">Prediksi yang perlu ditinjau</div>', unsafe_allow_html=True)
        low = results.sort_values("Confidence Score (%)").head(10)
        st.caption("10 ulasan dengan confidence terendah — kemungkinan bernada campuran atau di luar domain neobank.")
        st.dataframe(
            low[[text_col, "Prediksi Sentimen", "Confidence Score (%)"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                text_col: st.column_config.TextColumn(width="large"),
                "Confidence Score (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
            },
        )
