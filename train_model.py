import os
import re
import html
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed
)

# ============================================================
# PENGATURAN
# ============================================================
EXCEL_FILE = "HASIL_TUGAS_SCRAPING.xlsx"
BASE_MODEL = "indobenchmark/indobert-base-p1"
MODEL_DIR = Path("model_sentimen_neobank")
MAX_LENGTH = 128
RANDOM_SEED = 42

# Label angka: 0 = Negatif, 1 = Positif
LABEL2ID = {"Negatif": 0, "Positif": 1}
ID2LABEL = {0: "Negatif", 1: "Positif"}


def clean_text(text):
    """Pembersihan ringan yang konsisten untuk data latih dan data prediksi."""
    if pd.isna(text):
        return ""
    text = html.unescape(str(text))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_training_data():
    if not Path(EXCEL_FILE).exists():
        raise FileNotFoundError(
            f"File {EXCEL_FILE} tidak ditemukan. Letakkan file Excel di folder yang sama."
        )

    df_pos = pd.read_excel(EXCEL_FILE, sheet_name="Neobank_Bintang_5")
    df_neg = pd.read_excel(EXCEL_FILE, sheet_name="Neobank_Bintang_1")

    if "Teks Bersih" not in df_pos.columns or "Teks Bersih" not in df_neg.columns:
        raise ValueError("Kolom 'Teks Bersih' tidak ditemukan pada sheet Neobank.")

    df_pos = pd.DataFrame({
        "teks": df_pos["Teks Bersih"],
        "label": 1
    })
    df_neg = pd.DataFrame({
        "teks": df_neg["Teks Bersih"],
        "label": 0
    })

    data = pd.concat([df_pos, df_neg], ignore_index=True)
    data["teks"] = data["teks"].apply(clean_text)
    data = data[data["teks"].str.strip().ne("")].copy()

    # Hindari teks yang sama tetapi memiliki label berbeda
    label_count = data.groupby("teks")["label"].nunique()
    teks_konflik = label_count[label_count > 1].index
    if len(teks_konflik) > 0:
        data = data[~data["teks"].isin(teks_konflik)]

    data = data.drop_duplicates(subset=["teks"]).reset_index(drop=True)

    if data["label"].nunique() < 2:
        raise ValueError("Dataset harus memiliki dua kelas: positif dan negatif.")

    print("\n=== RINGKASAN DATA ===")
    print("Total data:", len(data))
    print("Negatif:", int((data["label"] == 0).sum()))
    print("Positif:", int((data["label"] == 1).sum()))
    return data


class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoded = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        pos_label=1,
        zero_division=0
    )
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def main():
    set_seed(RANDOM_SEED)
    data = load_training_data()

    # Pembagian 70% train, 15% validation, 15% test (stratified)
    train_df, temp_df = train_test_split(
        data,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=data["label"]
    )
    valid_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=temp_df["label"]
    )

    print("\n=== PEMBAGIAN DATA ===")
    print("Train:", len(train_df))
    print("Validation:", len(valid_df))
    print("Test:", len(test_df))

    print("\nMengunduh tokenizer dan model IndoBERT...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID
    )

    train_dataset = ReviewDataset(
        train_df["teks"], train_df["label"], tokenizer, MAX_LENGTH
    )
    valid_dataset = ReviewDataset(
        valid_df["teks"], valid_df["label"], tokenizer, MAX_LENGTH
    )
    test_dataset = ReviewDataset(
        test_df["teks"], test_df["label"], tokenizer, MAX_LENGTH
    )

    training_args = TrainingArguments(
        output_dir="training_output",
        num_train_epochs=3,
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=2,
        weight_decay=0.01,
        warmup_ratio=0.1,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=50,
        report_to="none",
        fp16=torch.cuda.is_available(),
        seed=RANDOM_SEED
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        compute_metrics=compute_metrics
    )

    print("\n=== MULAI TRAINING ===")
    trainer.train()

    print("\n=== EVALUASI DATA TEST ===")
    prediction_output = trainer.predict(test_dataset)
    y_true = prediction_output.label_ids
    y_pred = np.argmax(prediction_output.predictions, axis=1)

    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Negatif", "Positif"],
        zero_division=0
    ))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))

    with open(MODEL_DIR / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump({"0": "Negatif", "1": "Positif"}, f, ensure_ascii=False, indent=2)

    # Simpan laporan evaluasi agar dapat dilampirkan saat presentasi
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Negatif", "Positif"],
        zero_division=0
    )
    with open(MODEL_DIR / "laporan_evaluasi.txt", "w", encoding="utf-8") as f:
        f.write(report)
        f.write("\nConfusion Matrix:\n")
        f.write(str(confusion_matrix(y_true, y_pred, labels=[0, 1])))

    # ZIP dibuat dengan folder model_sentimen_neobank di dalamnya
    zip_name = "model_sentimen_neobank.zip"
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in MODEL_DIR.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, arcname=str(MODEL_DIR / file_path.relative_to(MODEL_DIR)))

    print("\nSELESAI.")
    print("Model tersimpan di:", MODEL_DIR)
    print("File model untuk dipindahkan ke aplikasi:", zip_name)
    print("Jika menggunakan Google Colab, unduh file ZIP tersebut.")


if __name__ == "__main__":
    main()
