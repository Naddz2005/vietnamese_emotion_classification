
import pandas as pd
import torch
import py_vncorenlp

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer


# ==========================================
# 1. CẤU HÌNH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models" / "vncorenlp"

MODEL_NAME = "vinai/phobert-base"

MAX_LENGTH = 192
BATCH_SIZE = 16

LABEL2ID = {
    "Anger": 0,
    "Disgust": 1,
    "Enjoyment": 2,
    "Fear": 3,
    "Other": 4,
    "Sadness": 5,
    "Surprise": 6
}


# ==========================================
# 2. KHỞI TẠO TOKENIZER VÀ SEGMENTER
# ==========================================

print("Đang khởi tạo VnCoreNLP...")

segmenter = py_vncorenlp.VnCoreNLP(
    annotators=["wseg"],
    save_dir=str(MODEL_DIR.resolve())
)

print("Đang tải PhoBERT Tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=False
)

print("Khởi tạo thành công!")


# ==========================================
# 3. XÂY DỰNG PYTORCH DATASET
# ==========================================

class EmotionDataset(Dataset):

    def __init__(self, dataframe):

        self.sentences = dataframe["Sentence"].tolist()

        self.labels = [
            LABEL2ID[label]
            for label in dataframe["Emotion"].tolist()
        ]

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, index):

        sentence = str(self.sentences[index])
        label = self.labels[index]

        # Tách từ tiếng Việt
        segmented = segmenter.word_segment(sentence)
        segmented_text = " ".join(segmented)

        # Tokenize
        encoding = tokenizer(
            segmented_text,
            add_special_tokens=True,
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long)
        }


# ==========================================
# 4. ĐỌC DỮ LIỆU
# ==========================================

def load_data(file_name):

    file_path = DATA_DIR / file_name

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    return pd.read_csv(file_path)


# ==========================================
# 5. TẠO DATASET VÀ DATALOADER
# ==========================================


def create_dataloaders(batch_size=BATCH_SIZE):

    train_df = load_data("train.csv")
    val_df = load_data("validation.csv")
    test_df = load_data("test.csv")

    train_dataset = EmotionDataset(train_df)
    val_dataset = EmotionDataset(val_df)
    test_dataset = EmotionDataset(test_df)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader

