
import requests
import zipfile
from pathlib import Path

MODEL_DIR = Path("models/vncorenlp")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master"

def download_file(url, destination):
    print(f"\nĐang tải: {destination.name}")

    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    with open(destination, "wb") as file:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                file.write(chunk)

    print(f"Đã tải xong: {destination.name}")


# 1. Tải file JAR
jar_path = MODEL_DIR / "VnCoreNLP-1.2.jar"

download_file(
    f"{BASE_URL}/VnCoreNLP-1.2.jar",
    jar_path
)

# 2. Tải thư mục models dưới dạng ZIP
zip_path = MODEL_DIR / "models.zip"

download_file(
    "https://github.com/vncorenlp/VnCoreNLP/archive/refs/heads/master.zip",
    zip_path
)

# 3. Giải nén thư mục models
print("\nĐang giải nén models...")

with zipfile.ZipFile(zip_path, "r") as zip_ref:
    for name in zip_ref.namelist():
        if "/models/" in name and not name.endswith("/"):
            relative_path = name.split("/models/", 1)[1]
            if not relative_path:
                continue

            target = MODEL_DIR / "models" / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)

            with zip_ref.open(name) as source:
                with open(target, "wb") as destination:
                    destination.write(source.read())

zip_path.unlink()

print("\nĐÃ TẢI VÀ GIẢI NÉN VnCoreNLP!")
