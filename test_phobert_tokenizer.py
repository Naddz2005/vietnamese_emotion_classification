from transformers import AutoTokenizer

print("Đang tải PhoBERT Tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    "vinai/phobert-base",
    use_fast=False
)

print("Tải PhoBERT Tokenizer thành công!")

text = "Hôm_nay tôi cảm_thấy rất vui vì mọi thứ đều tuyệt_vời !"

tokens = tokenizer.tokenize(text)
input_ids = tokenizer.encode(text)

print("\nVăn bản đầu vào:")
print(text)

print("\nCác token:")
print(tokens)

print("\nInput IDs:")
print(input_ids)

print("\nSố lượng token:", len(input_ids))