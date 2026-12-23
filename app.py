import re
import html
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import plotly.express as px
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS
from transformers import AutoTokenizer, AutoModelForSequenceClassification

APP_DIR = Path(__file__).parent
MODEL_DIR = APP_DIR / "model_sentimen_neobank"
MAX_LENGTH = 128

st.set_page_config(
    page_title="Analisis Sentimen Indonesia",
    page_icon="📊",
    layout="wide"
)


def clean_text(text):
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
    tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_DIR),
    local_files_only=True,
    use_fast=False
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device


def predict_texts(texts, tokenizer, model, device):
    cleaned = [clean_text(t) for t in texts]
    if any(not t for t in cleaned):
        raise ValueError("Ada teks kosong setelah proses cleaning.")

    all_probabilities = []
    batch_size = 16

    for start in range(0, len(cleaned), batch_size):
        batch = cleaned[start:start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = model(**encoded)
            probabilities = torch.softmax(outputs.logits, dim=1)

        all_probabilities.extend(probabilities.cpu().numpy())

    probabilities = np.array(all_probabilities)
    predicted_ids = probabilities.argmax(axis=1)

    labels = ["Positif" if idx == 1 else "Negatif" for idx in predicted_ids]
    return labels, probabilities


def read_uploaded_file(uploaded_file):
    suffix = Path(uploaded_file.name).suffix.lower()

    if suffix == ".csv":
        try:
            return pd.read_csv(uploaded_file, encoding="utf-8-sig")
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding="latin-1")
    elif suffix == ".xlsx":
        # Membaca semua sheet agar pengguna bisa memilih sheet Excel yang ingin dianalisis.
        return pd.read_excel(uploaded_file, sheet_name=None)
    else:
        raise ValueError("Format file tidak didukung. Gunakan CSV atau Excel .xlsx.")


def show_wordcloud(texts, title):
    corpus = " ".join(clean_text(t) for t in texts if clean_text(t))
    if not corpus.strip():
        st.info(f"Tidak ada teks untuk WordCloud {title}.")
        return

    # Stopword umum hanya untuk visualisasi WordCloud.
    # Kata negasi seperti tidak, bukan, belum tetap dipertahankan.
    stopwords_id = set(STOPWORDS).union({
        "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk",
        "dengan", "saya", "aku", "kamu", "kami", "kita", "ada",
        "atau", "karena", "tapi", "pada", "dalam", "nya", "aja",
        "sih", "lah", "dong", "min", "bang", "kak"
    })

    try:
        wc = WordCloud(
            width=900,
            height=450,
            background_color="white",
            stopwords=stopwords_id,
            collocations=False
        ).generate(corpus)
    except ValueError:
        st.info(f"Kata yang tersedia belum cukup untuk membuat WordCloud {title}.")
        return

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


st.title("📊 Aplikasi Analisis Sentimen Bahasa Indonesia")
st.caption("Model IndoBERT yang dilatih menggunakan ulasan neobank bintang 1 dan bintang 5.")

try:
    tokenizer, model, device = load_model()
except Exception as e:
    st.error(f"Model belum siap: {e}")
    st.info(
        "Langkah berikutnya: jalankan train_model.py di Google Colab, "
        "unduh model_sentimen_neobank.zip, lalu ekstrak folder modelnya "
        "di samping file app.py."
    )
    st.stop()

st.sidebar.success(f"Model aktif • Perangkat: {str(device).upper()}")
st.sidebar.write("Label: Positif dan Negatif")
tab_single, tab_batch, tab_dashboard = st.tabs([
    "🔎 Prediksi Teks",
    "📁 Batch Prediction",
    "📊 Dashboard"
])

with tab_single:
    st.subheader("Prediksi satu komentar")
    input_text = st.text_area(
        "Masukkan teks ulasan atau komentar:",
        height=140,
        placeholder="Contoh: Aplikasi sangat bagus dan mudah digunakan."
    )

    if st.button("Prediksi Sentimen", type="primary", key="single_predict"):
        if not input_text.strip():
            st.warning("Teks belum diisi. Masukkan komentar terlebih dahulu.")
        else:
            try:
                labels, probs = predict_texts(
                    [input_text], tokenizer, model, device
                )
                label = labels[0]
                prob_negative = float(probs[0][0])
                prob_positive = float(probs[0][1])
                confidence = max(prob_negative, prob_positive)

                st.markdown("### Hasil Prediksi")
                if label == "Positif":
                    st.success(f"Sentimen: {label}")
                else:
                    st.error(f"Sentimen: {label}")

                st.metric("Confidence Score", f"{confidence * 100:.2f}%")
                st.write(f"**Positif:** {prob_positive * 100:.2f}%")
                st.progress(prob_positive)
                st.write(f"**Negatif:** {prob_negative * 100:.2f}%")
                st.progress(prob_negative)
                st.caption(
                    "Confidence adalah probabilitas keluaran softmax model, "
                    "bukan jaminan bahwa prediksi selalu benar."
                )
            except Exception as e:
                st.error(f"Prediksi gagal: {e}")


with tab_batch:
    st.subheader("Analisis banyak ulasan sekaligus")
    st.write("Unggah file CSV atau Excel (.xlsx) yang memiliki kolom berisi teks ulasan.")
    uploaded_file = st.file_uploader(
        "Pilih file CSV / Excel",
        type=["csv", "xlsx"],
        key="batch_upload"
    )

    if uploaded_file is not None:
        try:
            loaded_data = read_uploaded_file(uploaded_file)

            # Jika Excel memiliki beberapa sheet, pengguna memilih sheet yang akan dianalisis.
            if isinstance(loaded_data, dict):
                if not loaded_data:
                    st.error("File Excel tidak memiliki sheet.")
                    st.stop()
                selected_sheet = st.selectbox(
                    "Pilih sheet Excel yang ingin dianalisis:",
                    options=list(loaded_data.keys())
                )
                df_upload = loaded_data[selected_sheet]
            else:
                df_upload = loaded_data

            if df_upload.empty:
                st.error("Sheet/file tidak memiliki baris data.")
            elif len(df_upload.columns) == 0:
                st.error("File tidak memiliki kolom.")
            else:
                st.success(f"File terbaca: {len(df_upload)} baris.")
                st.write("Pratinjau file:")
                st.dataframe(df_upload.head(5), use_container_width=True)

                text_col = st.selectbox(
                    "Pilih kolom yang berisi teks ulasan:",
                    options=list(df_upload.columns)
                )

                if st.button("Analisis Semua Data", type="primary"):
                    texts = df_upload[text_col].fillna("").astype(str)
                    valid_mask = texts.str.strip().ne("")
                    dropped = int((~valid_mask).sum())

                    if valid_mask.sum() == 0:
                        st.error("Kolom teks kosong. Pilih kolom lain atau isi teks terlebih dahulu.")
                    else:
                        valid_df = df_upload.loc[valid_mask].copy()
                        valid_texts = texts.loc[valid_mask].tolist()

                        progress = st.progress(0)
                        status = st.empty()
                        labels_all = []
                        probs_all = []

                        batch_size = 16
                        total = len(valid_texts)

                        for start in range(0, total, batch_size):
                            chunk = valid_texts[start:start + batch_size]
                            chunk_labels, chunk_probs = predict_texts(
                                chunk, tokenizer, model, device
                            )
                            labels_all.extend(chunk_labels)
                            probs_all.extend(chunk_probs.tolist())
                            done = min(start + len(chunk), total)
                            progress.progress(done / total)
                            status.write(f"Memproses {done} dari {total} ulasan...")

                        probs_all = np.array(probs_all)
                        valid_df["Prediksi Sentimen"] = labels_all
                        valid_df["Probabilitas Negatif (%)"] = np.round(probs_all[:, 0] * 100, 2)
                        valid_df["Probabilitas Positif (%)"] = np.round(probs_all[:, 1] * 100, 2)
                        valid_df["Confidence Score (%)"] = np.round(probs_all.max(axis=1) * 100, 2)

                        st.session_state["batch_results"] = valid_df
                        st.session_state["batch_text_col"] = text_col
                        st.session_state["batch_dropped"] = dropped
                        status.success("Analisis batch selesai.")

                        if dropped:
                            st.warning(f"{dropped} baris kosong dilewati.")

        except Exception as e:
            st.error(f"Gagal membaca file: {e}")

    if "batch_results" in st.session_state:
        results = st.session_state["batch_results"]
        st.markdown("### Preview hasil prediksi")
        st.write(f"Jumlah data yang berhasil dianalisis: **{len(results)}**")
        st.dataframe(results.head(100), use_container_width=True)

        csv_bytes = results.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Download Hasil (CSV)",
            data=csv_bytes,
            file_name="hasil_prediksi_sentimen.csv",
            mime="text/csv"
        )


with tab_dashboard:
    st.subheader("Dashboard hasil batch prediction")

    if "batch_results" not in st.session_state:
        st.info("Silakan lakukan Batch Prediction terlebih dahulu. Dashboard akan muncul otomatis.")
    else:
        results = st.session_state["batch_results"]
        counts = results["Prediksi Sentimen"].value_counts().reindex(
            ["Positif", "Negatif"], fill_value=0
        )
        total = int(counts.sum())
        positive_count = int(counts["Positif"])
        negative_count = int(counts["Negatif"])

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Ulasan", total)
        col2.metric("Positif", positive_count, f"{positive_count / total * 100:.1f}%")
        col3.metric("Negatif", negative_count, f"{negative_count / total * 100:.1f}%")

        chart_df = pd.DataFrame({
            "Sentimen": counts.index,
            "Jumlah": counts.values
        })

        left, right = st.columns(2)
        with left:
            pie = px.pie(
                chart_df,
                names="Sentimen",
                values="Jumlah",
                title="Proporsi Sentimen",
                hole=0.35
            )
            st.plotly_chart(pie, use_container_width=True)

        with right:
            bar = px.bar(
                chart_df,
                x="Sentimen",
                y="Jumlah",
                title="Jumlah Ulasan per Sentimen",
                text="Jumlah"
            )
            st.plotly_chart(bar, use_container_width=True)

        text_col = st.session_state.get("batch_text_col")
        st.markdown("### WordCloud berdasarkan sentimen")
        wc_left, wc_right = st.columns(2)

        with wc_left:
            st.markdown("#### 🟢 Ulasan Positif")
            positive_texts = results.loc[
                results["Prediksi Sentimen"] == "Positif", text_col
            ].astype(str).tolist()
            show_wordcloud(positive_texts, "WordCloud Positif")

        with wc_right:
            st.markdown("#### 🔴 Ulasan Negatif")
            negative_texts = results.loc[
                results["Prediksi Sentimen"] == "Negatif", text_col
            ].astype(str).tolist()
            show_wordcloud(negative_texts, "WordCloud Negatif")
