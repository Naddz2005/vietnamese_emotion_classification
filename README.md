import pypandoc

content = r"""# TÀI LIỆU THÔNG TIN ĐỀ TÀI

## Hệ thống phân loại cảm xúc bình luận tiếng Việt trên mạng xã hội

> **Mục đích tài liệu:** Tổng hợp thông tin kỹ thuật, dữ liệu, quy trình thực nghiệm, kết quả mô hình và tình trạng triển khai của đề tài để chuyển cho người phụ trách viết báo cáo.
>
> **Lưu ý khi sử dụng:** Tài liệu này được tổng hợp từ thông tin và kết quả đã thực hiện trong quá trình phát triển dự án. Những nội dung chưa có dữ liệu xác nhận được ghi rõ là _chưa xác nhận/chưa cung cấp_, không nên tự suy diễn hoặc đưa vào báo cáo như sự thật.

---

# 1. Tổng quan đề tài

## 1.1. Tên đề tài

**Hệ thống phân loại cảm xúc bình luận tiếng Việt trên mạng xã hội.**

Tên tiếng Anh có thể tham khảo: **Vietnamese Social Media Comment Emotion Classification System**.

## 1.2. Mục tiêu

Đề tài hướng đến xây dựng một hệ thống có khả năng tiếp nhận bình luận bằng tiếng Việt và tự động phân loại nội dung thành một trong bảy nhóm cảm xúc:

1. Anger – Tức giận
2. Disgust – Ghê tởm
3. Enjoyment – Vui thích
4. Fear – Sợ hãi
5. Other – Khác/không thuộc các nhóm cảm xúc còn lại
6. Sadness – Buồn bã
7. Surprise – Ngạc nhiên

Trọng tâm kỹ thuật của đề tài là ứng dụng mô hình ngôn ngữ tiền huấn luyện PhoBERT cho bài toán phân loại văn bản tiếng Việt, sau đó thực hiện fine-tuning một phần mô hình trên bộ dữ liệu cảm xúc của dự án.

Sản phẩm hướng tới là một ứng dụng cho phép người dùng nhập bình luận tiếng Việt, nhận nhãn cảm xúc dự đoán và xem xác suất dự đoán của cả bảy lớp.

## 1.3. Phạm vi hiện tại

- Ngôn ngữ xử lý: tiếng Việt.
- Đơn vị đầu vào: một bình luận/văn bản ngắn.
- Bài toán: phân loại đơn nhãn với 7 lớp.
- Mô hình chính được lựa chọn: PhoBERT base (`vinai/phobert-base`).
- Mô hình đang được dùng để suy luận: Model 4 – Weighted Partial Fine-tuning PhoBERT.
- Quy trình tiền xử lý có sử dụng VnCoreNLP để tách từ tiếng Việt.
- Đã xây dựng được script suy luận `inference.py` và kiểm thử bằng terminal.
- Giao diện Streamlit là bước dự kiến tiếp theo; chưa được xác nhận là đã hoàn thành.

---

# 2. Bài toán và ý nghĩa

## 2.1. Mô tả bài toán

Cho một bình luận tiếng Việt đầu vào, hệ thống cần dự đoán bình luận đó thuộc một trong bảy nhãn cảm xúc đã định nghĩa.

Có thể biểu diễn bài toán dưới dạng:

- Đầu vào: câu/bình luận tiếng Việt \(x\).
- Đầu ra: nhãn cảm xúc dự đoán \(\hat{y}\) thuộc tập 7 nhãn.
- Ngoài nhãn dự đoán, hệ thống còn trả về phân phối xác suất dự đoán trên toàn bộ bảy lớp.

Mô hình thực hiện phân loại đơn nhãn: mỗi bình luận nhận một nhãn dự đoán có xác suất cao nhất, không phải gán đồng thời nhiều nhãn.

## 2.2. Ý nghĩa ứng dụng

Một hệ thống phân loại cảm xúc có thể hỗ trợ:

- Khảo sát xu hướng cảm xúc của người dùng thông qua bình luận.
- Tổng hợp phản hồi tích cực, tiêu cực hoặc các trạng thái cảm xúc cụ thể.
- Hỗ trợ phân tích nội dung thảo luận trên mạng xã hội.
- Làm cơ sở cho các chức năng thống kê, trực quan hóa hoặc phân tích phản hồi ở các giai đoạn phát triển sau.

Các ý nghĩa trên là định hướng ứng dụng. Dự án hiện tại chưa xác nhận đã triển khai hệ thống thu thập bình luận trực tiếp từ mạng xã hội hay phân tích dữ liệu theo thời gian thực.

---

# 3. Dữ liệu

## 3.1. Quy mô dữ liệu

Sau quá trình làm sạch và chia tập, bộ dữ liệu đang sử dụng có tổng cộng **6.920 mẫu**:

| Tập dữ liệu   |  Số lượng |
| ------------- | --------: |
| Train         |     5.542 |
| Validation    |       686 |
| Test          |       692 |
| **Tổng cộng** | **6.920** |

Tỷ lệ chia dữ liệu: 80% Train, 10% Validation và 10% Test.

Dữ liệu có hai trường chính:

- `Emotion`: nhãn cảm xúc.
- `Sentence`: nội dung câu/bình luận.

## 3.2. Các nhãn và mã hóa

Ánh xạ nhãn được sử dụng trong dự án:

| Nhãn      | Mã số |
| --------- | ----: |
| Anger     |     0 |
| Disgust   |     1 |
| Enjoyment |     2 |
| Fear      |     3 |
| Other     |     4 |
| Sadness   |     5 |
| Surprise  |     6 |

Đây là ánh xạ được dùng thống nhất trong quá trình huấn luyện và suy luận.

## 3.3. Phân bố nhãn trên tập Train

| Nhãn      | Số mẫu Train |
| --------- | -----------: |
| Anger     |          391 |
| Disgust   |        1.069 |
| Enjoyment |        1.558 |
| Fear      |          316 |
| Other     |        1.020 |
| Sadness   |          947 |
| Surprise  |          241 |
| **Tổng**  |    **5.542** |

Nhận xét:

- Dữ liệu có sự mất cân bằng giữa các lớp.
- Enjoyment có số lượng mẫu lớn nhất: 1.558.
- Surprise có số lượng mẫu nhỏ nhất: 241.
- Fear và Anger cũng có số lượng mẫu tương đối thấp so với Enjoyment.

Sự mất cân bằng này là lý do dự án xây dựng thêm các mô hình sử dụng trọng số lớp (class weights) để thử nghiệm ảnh hưởng của việc tăng mức phạt đối với các lớp ít mẫu.

## 3.4. Thống kê văn bản

Thống kê đã ghi nhận trên dữ liệu kết hợp:

- Độ dài trung bình: khoảng 55,96 ký tự.
- Số từ trung bình: khoảng 14,01 từ.

Các thống kê này là số liệu đã được ghi nhận trong quá trình kiểm tra dữ liệu.

## 3.5. Làm sạch và chia dữ liệu

Dữ liệu đã trải qua bước làm sạch trước khi đưa vào mô hình và được chia thành Train, Validation, Test theo tỷ lệ 80/10/10.

Dự án có sử dụng VnCoreNLP để phân đoạn từ tiếng Việt.

**Thông tin chưa nên tự khẳng định nếu chưa kiểm tra lại mã tiền xử lý:** các quy tắc cụ thể như loại bỏ URL, emoji, ký tự đặc biệt, chuẩn hóa chữ hoa/chữ thường, xử lý trùng lặp hoặc cách xử lý dữ liệu thiếu. Người viết báo cáo cần đối chiếu script làm sạch thực tế trước khi mô tả chi tiết các thao tác này.

---

# 4. Tiền xử lý và biểu diễn đầu vào

## 4.1. Công cụ

- Thư viện xử lý mô hình: Hugging Face Transformers.
- Tokenizer: PhoBERT tokenizer của `vinai/phobert-base`.
- Phân đoạn từ tiếng Việt: VnCoreNLP, annotator `wseg`.
- Độ dài chuỗi đầu vào tối đa: `MAX_LENGTH = 192`.

## 4.2. Quy trình tiền xử lý

Quy trình được sử dụng trong `src/dataset.py` và được tái hiện trong `inference.py`:

1. Lấy nội dung câu/bình luận.
2. Chuyển nội dung về kiểu chuỗi nếu cần.
3. Dùng VnCoreNLP với annotator `wseg` để phân đoạn từ tiếng Việt.
4. Nối các từ sau phân đoạn bằng dấu cách.
5. Đưa văn bản đã phân đoạn vào PhoBERT tokenizer.
6. Thêm các token đặc biệt.
7. Đệm (padding) đến độ dài tối đa 192 token.
8. Cắt bớt nếu vượt quá độ dài tối đa (truncation).
9. Tạo `attention_mask`.
10. Chuyển các tensor đầu vào lên thiết bị đang chạy mô hình (GPU nếu CUDA khả dụng).

Các tham số tokenizer:

```python
encoding = tokenizer(
    segmented_text,
    add_special_tokens=True,
    max_length=192,
    padding="max_length",
    truncation=True,
    return_attention_mask=True,
    return_tensors="pt"
)
```

Tokenizer được khởi tạo với:

```python
AutoTokenizer.from_pretrained(
    "vinai/phobert-base",
    use_fast=False
)
```

## 4.3. Yêu cầu nhất quán giữa huấn luyện và suy luận

Tiền xử lý khi dự đoán phải tương thích với tiền xử lý lúc huấn luyện. Đặc biệt:

- Cùng mô hình tokenizer `vinai/phobert-base`.
- Cùng cấu hình `use_fast=False`.
- Cùng VnCoreNLP `wseg`.
- Cùng cách nối các từ bằng dấu cách.
- Cùng `MAX_LENGTH = 192`.
- Cùng cấu hình special tokens, padding, truncation và attention mask.

Không nên tự ý thêm các bước chuẩn hóa văn bản mới trong `inference.py` nếu những bước đó không có trong pipeline huấn luyện, vì có thể làm thay đổi phân phối đầu vào của mô hình.

---

# 5. Mô hình PhoBERT

## 5.1. Mô hình nền

Mô hình nền được sử dụng là:

- Tên: `vinai/phobert-base`.
- Kiến trúc: RoBERTa.
- Hidden size: 768.
- Số lớp đầu ra: 7.
- Tổng số tham số: 135.003.655.

PhoBERT là mô hình ngôn ngữ tiền huấn luyện dành cho tiếng Việt. Trong dự án này, mô hình được sử dụng làm bộ mã hóa văn bản và kết hợp với classification head để dự đoán nhãn cảm xúc.

## 5.2. Classification head

Mô hình được sử dụng cho bài toán phân loại chuỗi với đầu ra gồm bảy lớp tương ứng bảy nhãn cảm xúc.

Các tham số của classification head được huấn luyện trên bộ dữ liệu của đề tài.

Khi khởi tạo kiến trúc phân loại từ checkpoint PhoBERT gốc, thư viện Transformers có thể thông báo một số trọng số của language modeling head là `UNEXPECTED` và trọng số classification head là `MISSING`. Đây là hiện tượng có thể xuất hiện khi chuyển từ checkpoint mô hình ngôn ngữ sang kiến trúc phân loại. Trong dự án, checkpoint phân loại đã huấn luyện sau đó được nạp thành công.

---

# 6. Thiết kế thực nghiệm: bốn mô hình

Dự án triển khai bốn cấu hình để so sánh hai yếu tố:

1. Đóng băng toàn bộ Encoder hay fine-tuning một phần Encoder.
2. Sử dụng CrossEntropyLoss thông thường hay CrossEntropyLoss có trọng số lớp.

## 6.1. Model 1 – Frozen PhoBERT

- Sử dụng PhoBERT base làm Encoder.
- Đóng băng toàn bộ tham số Encoder.
- Chỉ huấn luyện classification head.
- Hàm mất mát: CrossEntropyLoss thông thường.

Mục đích: tạo mô hình cơ sở để đánh giá khả năng phân loại khi giữ nguyên biểu diễn của PhoBERT và chỉ học lớp phân loại.

## 6.2. Model 2 – Weighted Frozen PhoBERT

- Đóng băng toàn bộ Encoder.
- Chỉ huấn luyện classification head.
- Sử dụng Weighted CrossEntropyLoss.
- Trọng số lớp được tính để hỗ trợ các lớp có ít mẫu hơn.

Mục đích: đánh giá tác động của class weights khi Encoder vẫn được đóng băng.

## 6.3. Model 3 – Partial Fine-tuning PhoBERT

- Sử dụng PhoBERT base.
- Đóng băng phần lớn Encoder.
- Mở khóa hai lớp Encoder cuối cùng để huấn luyện.
- Classification head được huấn luyện.
- Hàm mất mát: CrossEntropyLoss thông thường.

Cấu hình mở khóa hai lớp cuối giúp mô hình điều chỉnh một phần biểu diễn ngôn ngữ theo dữ liệu cảm xúc của đề tài, đồng thời hạn chế số lượng tham số phải cập nhật.

## 6.4. Model 4 – Weighted Partial Fine-tuning PhoBERT

Đây là cấu hình kết hợp hai kỹ thuật:

- Mở khóa hai lớp Encoder cuối cùng.
- Đóng băng các lớp Encoder còn lại.
- Huấn luyện classification head.
- Sử dụng Weighted CrossEntropyLoss.

Model 4 là mô hình được chọn để sử dụng trong bước suy luận hiện tại.

## 6.5. So sánh cấu hình

| Thành phần           | Model 1      | Model 2               | Model 3            | Model 4               |
| -------------------- | ------------ | --------------------- | ------------------ | --------------------- |
| Encoder              | Đóng băng    | Đóng băng             | Mở khóa 2 lớp cuối | Mở khóa 2 lớp cuối    |
| Classification head  | Huấn luyện   | Huấn luyện            | Huấn luyện         | Huấn luyện            |
| Loss                 | CrossEntropy | Weighted CrossEntropy | CrossEntropy       | Weighted CrossEntropy |
| Fine-tuning một phần | Không        | Không                 | Có                 | Có                    |
| Class weights        | Không        | Có                    | Không              | Có                    |

---

# 7. Cấu hình huấn luyện

## 7.1. Cấu hình chung

Các mô hình được huấn luyện với những thông số chính:

| Tham số                 | Giá trị |
| ----------------------- | ------: |
| Số epoch                |       5 |
| Batch size              |       2 |
| Max sequence length     |     192 |
| Optimizer               |   AdamW |
| Weight decay            |    0,01 |
| Gradient clipping       |     1,0 |
| Learning rate scheduler |  Linear |
| Warmup ratio            |     10% |

Batch size 2 được sử dụng trong các script huấn luyện hiện tại do giới hạn bộ nhớ GPU.

## 7.2. Learning rate

Đối với các mô hình Frozen:

- Classification head learning rate: `2e-4`.
- Encoder bị đóng băng nên không cập nhật learning rate để huấn luyện Encoder.

Đối với các mô hình Partial Fine-tuning:

- Encoder learning rate: `2e-5`.
- Classification head learning rate: `2e-4`.

## 7.3. Class weights

Trọng số bảy lớp được sử dụng cho Model 2 và Model 4:

```python
[
    2.0248,
    0.7406,
    0.5082,
    2.5054,
    0.7762,
    0.8360,
    3.2851
]
```

Thứ tự tương ứng:

| Nhãn      | Trọng số |
| --------- | -------: |
| Anger     |   2.0248 |
| Disgust   |   0.7406 |
| Enjoyment |   0.5082 |
| Fear      |   2.5054 |
| Other     |   0.7762 |
| Sadness   |   0.8360 |
| Surprise  |   3.2851 |

Các lớp có trọng số lớn hơn sẽ đóng góp mức phạt lớn hơn vào hàm mất mát khi mô hình dự đoán sai mẫu thuộc lớp đó.

## 7.4. Thiết bị và môi trường

Môi trường đã được xác nhận trong quá trình chạy:

- Hệ điều hành: Windows.
- Python: 3.12.0.
- PyTorch: 2.14.1+cu126.
- CUDA khả dụng: True.
- CUDA runtime được PyTorch báo cáo: 12.6.
- GPU: NVIDIA GeForce MX230.
- Bộ nhớ GPU: 2 GB.
- Mô hình chạy trên thiết bị CUDA khi khả dụng.

Lưu ý: Phiên bản CUDA hiển thị trong công cụ quản lý GPU và phiên bản CUDA mà bản PyTorch được biên dịch/hỗ trợ có thể khác nhau. Thông tin thực tế đã xác nhận trong môi trường huấn luyện là PyTorch nhận CUDA 12.6 và `torch.cuda.is_available()` trả về True.

---

# 8. Kết quả huấn luyện và lựa chọn mô hình

## 8.1. Tiêu chí lựa chọn

Validation được sử dụng để theo dõi chất lượng mô hình và lựa chọn checkpoint tốt nhất.

Chỉ số được quan tâm đặc biệt là Macro F1 vì dữ liệu có mất cân bằng lớp. Macro F1 tính F1 riêng cho từng lớp rồi lấy trung bình không trọng số, nhờ đó mỗi lớp có vai trò ngang nhau trong chỉ số tổng hợp.

Test được dùng để đánh giá cuối cùng. Không nên sử dụng Test để điều chỉnh siêu tham số hoặc lựa chọn checkpoint.

## 8.2. Kết quả Validation tổng hợp

| Mô hình                                | Validation Accuracy | Validation Macro F1 |
| -------------------------------------- | ------------------: | ------------------: |
| Model 1 – Frozen                       |              0,5423 |              0,4844 |
| Model 2 – Weighted Frozen              |              0,5321 |              0,4872 |
| Model 3 – Partial Fine-tuning          |              0,5904 |              0,5423 |
| Model 4 – Weighted Partial Fine-tuning |          **0,6006** |          **0,5605** |

Nhận xét:

- Model 2 có Macro F1 nhỉnh hơn Model 1, nhưng Accuracy thấp hơn.
- Model 3 cải thiện đáng kể so với hai mô hình Frozen.
- Model 4 đạt Accuracy và Macro F1 Validation cao nhất trong bốn cấu hình.
- So với Model 3, Model 4 tăng khoảng 1,02 điểm phần trăm Accuracy và 1,82 điểm phần trăm Macro F1 trên Validation.

Vì vậy, Model 4 được lựa chọn làm mô hình sử dụng trong bước suy luận.

## 8.3. Kết quả theo từng lớp trên Validation

| Nhãn      | Model 1 F1 | Model 2 F1 | Model 3 F1 | Model 4 F1 |
| --------- | ---------: | ---------: | ---------: | ---------: |
| Anger     |     0,4419 |     0,4583 |     0,4536 |     0,4681 |
| Disgust   |     0,4659 |     0,4508 |     0,5214 |     0,5188 |
| Enjoyment |     0,6667 |     0,6580 |     0,7494 |     0,7596 |
| Fear      |     0,4255 |     0,4062 |     0,5067 |     0,4923 |
| Other     |     0,4370 |     0,4714 |     0,5116 |     0,5076 |
| Sadness   |     0,5455 |     0,5325 |     0,5625 |     0,6100 |
| Surprise  |     0,4082 |     0,4333 |     0,4912 |     0,5672 |

Model 4 không cải thiện tất cả các lớp so với Model 3. Model 4 có F1 cao hơn ở Anger, Enjoyment, Sadness và Surprise, nhưng thấp hơn một chút ở Disgust, Fear và Other.

## 8.4. Theo dõi quá trình huấn luyện Model 3

| Epoch | Train Loss | Train Accuracy | Train Macro F1 | Val Loss | Val Accuracy | Val Macro F1 |
| ----: | ---------: | -------------: | -------------: | -------: | -----------: | -----------: |
|     1 |     1,5143 |         0,4318 |         0,3202 |   1,2420 |       0,5539 |       0,4900 |
|     2 |     1,2663 |         0,5725 |         0,5069 |   1,2122 |       0,5831 |       0,5206 |
|     3 |     1,1854 |         0,6010 |         0,5410 |   1,3816 |       0,5904 |   **0,5423** |
|     4 |     1,1093 |         0,6413 |         0,5924 |   1,4815 |       0,5758 |       0,5197 |
|     5 |     1,0269 |         0,6682 |         0,6237 |   1,4886 |       0,5845 |       0,5309 |

Model 3 đạt Validation Macro F1 tốt nhất ở Epoch 3. Sau đó Train Loss tiếp tục giảm và Train Accuracy tăng, trong khi Validation Loss tăng. Đây là dấu hiệu cho thấy mô hình có thể bắt đầu overfit sau Epoch 3.

## 8.5. Theo dõi quá trình huấn luyện Model 4

| Epoch | Train Loss | Train Accuracy | Train Macro F1 | Val Loss | Val Accuracy | Val Macro F1 |
| ----: | ---------: | -------------: | -------------: | -------: | -----------: | -----------: |
|     1 |     1,5826 |         0,4139 |         0,3301 |   1,3371 |       0,5146 |       0,4826 |
|     2 |     1,3481 |         0,5642 |         0,5225 |   1,3505 |       0,5554 |       0,5309 |
|     3 |     1,2483 |         0,6016 |         0,5615 |   1,4300 |       0,5889 |       0,5519 |
|     4 |     1,1739 |         0,6373 |         0,5977 |   1,5351 |       0,5977 |       0,5596 |
|     5 |     1,0877 |         0,6617 |         0,6263 |   1,5556 |   **0,6006** |   **0,5605** |

Model 4 có Validation Macro F1 cao nhất ở Epoch 5. Tuy nhiên, Validation Loss tăng qua các epoch trong khi Train Loss giảm. Đây là điểm cần thảo luận thận trọng khi phân tích khả năng tổng quát hóa.

---

# 9. Đánh giá Model 4 trên Test

## 9.1. Các chỉ số tổng thể

Model 4 được đánh giá trên 692 mẫu Test.

| Chỉ số          |    Kết quả |
| --------------- | ---------: |
| Accuracy        |     0,6127 |
| Macro Precision |     0,5989 |
| Macro Recall    |     0,5805 |
| Macro F1        | **0,5879** |
| Weighted F1     |     0,6108 |

Số mẫu dự đoán đúng: **424/692**.

Accuracy 0,6127 tương đương khoảng 61,27% số mẫu Test được phân loại đúng.

## 9.2. Classification report theo lớp

| Nhãn             |  Precision |     Recall |   F1-score | Support |
| ---------------- | ---------: | ---------: | ---------: | ------: |
| Anger            |     0,4688 |     0,3750 |     0,4167 |      40 |
| Disgust          |     0,5984 |     0,5802 |     0,5891 |     131 |
| Enjoyment        |     0,6616 |     0,6788 |     0,6701 |     193 |
| Fear             |     0,6809 |     0,6957 |     0,6882 |      46 |
| Other            |     0,5373 |     0,5581 |     0,5475 |     129 |
| Sadness          |     0,6452 |     0,6897 |     0,6667 |     116 |
| Surprise         |     0,6000 |     0,4865 |     0,5373 |      37 |
| **Macro avg**    | **0,5989** | **0,5805** | **0,5879** | **692** |
| **Weighted avg** | **0,6106** | **0,6127** | **0,6108** | **692** |

## 9.3. Nhận xét kết quả theo lớp

- Fear có F1-score cao nhất: 0,6882.
- Enjoyment đạt F1-score 0,6701.
- Sadness đạt F1-score 0,6667.
- Anger có F1-score thấp nhất: 0,4167.
- Surprise đạt F1-score 0,5373; Recall là 0,4865.
- Other đạt F1-score 0,5475.

Cần lưu ý support của các lớp không đồng đều. Những lớp có ít mẫu Test như Surprise (37), Anger (40) và Fear (46) có thể có chỉ số biến động đáng kể theo từng mẫu dự đoán.

## 9.4. So sánh Model 3 và Model 4 trên Test

| Chỉ số          | Model 3 | Model 4 | Chênh lệch Model 4 - Model 3 |
| --------------- | ------: | ------: | ---------------------------: |
| Accuracy        |  0,6069 |  0,6127 |                      +0,0058 |
| Macro Precision |  0,5774 |  0,5989 |                      +0,0215 |
| Macro Recall    |  0,5637 |  0,5805 |                      +0,0168 |
| Macro F1        |  0,5628 |  0,5879 |                      +0,0251 |
| Weighted F1     |  0,6039 |  0,6108 |                      +0,0069 |

Chênh lệch F1 theo từng lớp:

| Nhãn      | Model 3 F1 | Model 4 F1 | Chênh lệch |
| --------- | ---------: | ---------: | ---------: |
| Anger     |     0,4304 |     0,4167 |    -0,0137 |
| Disgust   |     0,6198 |     0,5891 |    -0,0307 |
| Enjoyment |     0,6857 |     0,6701 |    -0,0156 |
| Fear      |     0,6408 |     0,6882 |    +0,0474 |
| Other     |     0,5263 |     0,5475 |    +0,0212 |
| Sadness   |     0,6508 |     0,6667 |    +0,0159 |
| Surprise  |     0,3860 |     0,5373 |    +0,1513 |

Nhận xét:

- Model 4 có các chỉ số tổng thể cao hơn Model 3 trên lần đánh giá Test đã thực hiện.
- Model 4 cải thiện rõ nhất ở lớp Surprise.
- Model 4 giảm F1 ở Anger, Disgust và Enjoyment so với Model 3.
- Không nên kết luận Model 4 tốt hơn ở tất cả các lớp.

**Lưu ý về quy trình thực nghiệm:** Model 3 đã được đánh giá trên Test trước đó. Vì vậy, kết quả Model 3 Test nên được trình bày như thông tin so sánh tham khảo đã có, đồng thời cần nêu rõ việc đánh giá Test sớm nếu báo cáo yêu cầu mô tả chặt chẽ quy trình thực nghiệm. Không sử dụng kết quả Test để tiếp tục điều chỉnh mô hình.

## 9.5. Một số nhầm lẫn trong Confusion Matrix của Model 4

Các cặp nhầm lẫn nổi bật đã ghi nhận:

- Anger bị dự đoán thành Disgust: 13 mẫu.
- Disgust bị dự đoán thành Enjoyment: 20 mẫu.
- Disgust bị dự đoán thành Other: 16 mẫu.
- Enjoyment bị dự đoán thành Other: 22 mẫu.
- Other bị dự đoán thành Enjoyment: 21 mẫu.
- Sadness bị dự đoán thành Enjoyment: 13 mẫu.
- Surprise bị dự đoán thành Enjoyment: 11 mẫu.

Số mẫu dự đoán đúng theo từng lớp:

| Nhãn      | Dự đoán đúng / Tổng mẫu |
| --------- | ----------------------: |
| Anger     |                   15/40 |
| Disgust   |                  76/131 |
| Enjoyment |                 131/193 |
| Fear      |                   32/46 |
| Other     |                  72/129 |
| Sadness   |                  80/116 |
| Surprise  |                   18/37 |

Các nhầm lẫn trên có thể được dùng để phân tích những lớp cảm xúc có biểu hiện ngôn ngữ gần nhau hoặc những lớp mà mô hình còn khó phân biệt.

---

# 10. Phân tích ưu điểm, hạn chế và hướng phát triển

## 10.1. Ưu điểm

1. Sử dụng PhoBERT – mô hình ngôn ngữ tiền huấn luyện dành cho tiếng Việt.
2. Có bước phân đoạn từ tiếng Việt bằng VnCoreNLP trước khi tokenization.
3. Thử nghiệm nhiều cấu hình thay vì chỉ huấn luyện một mô hình.
4. Có so sánh giữa Frozen Encoder và Partial Fine-tuning.
5. Có đánh giá ảnh hưởng của class weights đối với dữ liệu mất cân bằng.
6. Sử dụng Validation để lựa chọn checkpoint.
7. Có báo cáo các chỉ số Accuracy, Precision, Recall, Macro F1, Weighted F1 và classification report.
8. Đã xây dựng được pipeline suy luận sử dụng checkpoint Model 4.
9. Đã kiểm thử dự đoán trên các bình luận tiếng Việt nhập trực tiếp.

## 10.2. Hạn chế

1. Quy mô dữ liệu hiện tại là 6.920 mẫu, còn tương đối hạn chế đối với một bài toán ngôn ngữ có nhiều sắc thái biểu đạt.
2. Dữ liệu mất cân bằng giữa các lớp.
3. Một số lớp có F1 thấp, đặc biệt là Anger.
4. Các lớp cảm xúc có thể có biểu hiện ngôn ngữ gần nhau, dẫn đến nhầm lẫn.
5. Mô hình có thể đưa ra xác suất Softmax cao cho chuỗi không có ý nghĩa. Xác suất cao không đảm bảo dự đoán đúng.
6. Cơ chế kiểm tra đầu vào hiện tại chỉ là kiểm tra cơ bản, chưa hiểu ngữ nghĩa của câu.
7. Chưa có bằng chứng về đánh giá calibration của xác suất.
8. GPU có 2 GB VRAM nên batch size phải đặt ở mức 2 trong cấu hình hiện tại.
9. Giao diện Streamlit và các chức năng triển khai hoàn chỉnh chưa được xác nhận là đã hoàn thành.

## 10.3. Hướng phát triển

Các hướng có thể xem xét trong giai đoạn sau:

- Bổ sung dữ liệu cho các lớp có ít mẫu.
- Phân tích sâu hơn các cặp nhãn thường bị nhầm lẫn.
- Thử nghiệm thêm các phương pháp xử lý mất cân bằng dữ liệu.
- Đánh giá khả năng hiệu chuẩn xác suất và lựa chọn ngưỡng cảnh báo phù hợp trên Validation.
- Cải thiện kiểm tra đầu vào nhưng tránh loại bỏ nhầm những bình luận ngắn có ý nghĩa.
- Xây dựng giao diện Streamlit cho phép nhập bình luận và hiển thị kết quả.
- Có thể phát triển chức năng phân loại hàng loạt từ tệp CSV ở giai đoạn sau.
- Nếu mở rộng sang dữ liệu mạng xã hội thực tế, cần kiểm tra chất lượng dữ liệu và khác biệt giữa dữ liệu thực tế với dữ liệu huấn luyện.

---

# 11. Pipeline suy luận hiện tại

## 11.1. Tệp và checkpoint

Các thành phần chính:

- `inference.py`: script tải mô hình và thực hiện dự đoán.
- `src/model.py`: định nghĩa kiến trúc mô hình và ánh xạ nhãn.
- `models/vncorenlp`: thư mục mô hình VnCoreNLP.
- `checkpoints/best_partial_finetune_weighted_phobert.pt`: checkpoint Model 4 tốt nhất.

Checkpoint lưu các thông tin như:

- Epoch tốt nhất.
- `model_state_dict`.
- Best Validation Macro F1.
- Tên mô hình nền.
- Số nhãn.
- Số lớp Encoder mở khóa.
- Learning rate của Encoder và classification head.

## 11.2. Cách tải mô hình

Quy trình hiện tại:

1. Tải PhoBERT tokenizer.
2. Khởi tạo VnCoreNLP.
3. Khởi tạo kiến trúc sequence classification với cấu hình Partial Fine-tuning.
4. Đọc checkpoint Model 4.
5. Nạp `checkpoint["model_state_dict"]` vào mô hình.
6. Chuyển mô hình lên CUDA nếu khả dụng.
7. Chuyển sang chế độ đánh giá bằng `model.eval()`.

Thông tin tải thành công đã được kiểm thử:

- Best Epoch: 5.
- Best Validation Macro F1: 0,5605.
- Device: cuda.

## 11.3. Hàm dự đoán

Hàm `predict_emotion(text)` thực hiện:

1. Kiểm tra đầu vào bằng `validate_input`.
2. Tiền xử lý và tokenization.
3. Đưa tensor vào mô hình trong `torch.no_grad()`.
4. Lấy logits.
5. Áp dụng Softmax để tính xác suất bảy lớp.
6. Chọn lớp có xác suất cao nhất.
7. Trả về nhãn, độ tin cậy và xác suất của từng lớp.

Cấu trúc kết quả:

```python
{
    "predicted_label": "Sadness",
    "confidence": 99.71,
    "probabilities": {
        "Anger": 0.01,
        "Disgust": 0.05,
        "Enjoyment": 0.14,
        "Fear": 0.00,
        "Other": 0.07,
        "Sadness": 99.71,
        "Surprise": 0.00
    }
}
```

Các con số trong ví dụ trên là kết quả minh họa từ lần kiểm thử bình luận “Hôm nay tôi buồn”, không phải kết quả cố định cho mọi đầu vào.

## 11.4. Kiểm tra đầu vào hiện tại

Hàm `validate_input()` đã được bổ sung để:

- Từ chối nội dung rỗng.
- Từ chối nội dung không có chữ cái (ví dụ chỉ có số hoặc ký tự đặc biệt).
- Có một quy tắc đơn giản để phát hiện chuỗi lặp một ký tự.

Đây chỉ là kiểm tra hình thức. Những chuỗi có chữ cái nhưng vô nghĩa vẫn có thể vượt qua. Vì vậy, báo cáo cần mô tả đây là bước kiểm tra đầu vào cơ bản, không phải bộ phát hiện ngôn ngữ vô nghĩa hoàn chỉnh.

## 11.5. Kết quả kiểm thử suy luận đã ghi nhận

Một số trường hợp đã chạy trực tiếp trên terminal:

| Đầu vào                             | Nhãn dự đoán                    | Độ tin cậy |
| ----------------------------------- | ------------------------------- | ---------: |
| Hôm nay tôi buồn                    | Sadness                         |     99,71% |
| Hình như mọi thứ đang chống lại tôi | Other                           |     94,68% |
| MU hôm nay đá hay quá               | Enjoyment                       |     73,56% |
| `hjbhb j`                           | Enjoyment                       |     98,02% |
| `123456`                            | Bị từ chối bởi kiểm tra đầu vào |          — |
| `!!!???`                            | Bị từ chối bởi kiểm tra đầu vào |          — |
| `jfàn`                              | Enjoyment                       |     38,52% |
| `dádấddâdavdavad`                   | Anger                           |     75,61% |

Các kết quả này cho thấy pipeline suy luận hoạt động, nhưng cũng minh họa giới hạn của mô hình khi gặp chuỗi vô nghĩa hoặc văn bản không rõ nghĩa. Không nên dùng một vài ví dụ kiểm thử này để kết luận chất lượng tổng quát của mô hình; đánh giá chính thức dựa trên tập Test đã nêu ở phần 9.

---

# 12. Cấu trúc dự án và các thành phần liên quan

Các đường dẫn và tên tệp đã được sử dụng trong quá trình phát triển:

```text
Vietnamese_Emotion_Classification/
│
├── dataset/
│   └── processed/
│
├── models/
│   └── vncorenlp/
│
├── checkpoints/
│   ├── best_frozen_phobert.pt
│   ├── best_weighted_frozen_phobert.pt
│   ├── best_partial_finetune_phobert.pt
│   └── best_partial_finetune_weighted_phobert.pt
│
├── results/
│   ├── label_mapping.json
│   ├── model4_classification_report.txt
│   ├── model4_classification_report.csv
│   ├── model4_test_metrics.csv
│   ├── confusion_matrix_model4_test.png
│   └── model4_confusion_matrix.csv
│
├── src/
│   ├── model.py
│   ├── dataset.py
│   └── train_partial_finetune_weighted.py
│
└── inference.py
```

Đây là cấu trúc các thành phần đã được nhắc đến trong quá trình thực hiện. Cần đối chiếu thư mục thực tế trước khi đưa cây thư mục này vào báo cáo cuối cùng, vì có thể còn những tệp khác hoặc có thay đổi sau đó.

---

# 13. Những thông tin người viết báo cáo cần xác nhận thêm

Để báo cáo chính thức chính xác, người viết nên hỏi lại hoặc kiểm tra mã nguồn/tài liệu gốc đối với các nội dung sau:

1. **Nguồn dữ liệu:** tên bộ dữ liệu, nơi thu thập/tải, giấy phép, thời điểm thu thập và đặc điểm nguồn bình luận. Hiện tài liệu này chưa có tên nguồn cụ thể.
2. **Quy trình làm sạch đầy đủ:** các bước xử lý URL, emoji, dấu câu, chữ hoa/thường, dữ liệu trùng lặp, dữ liệu thiếu (nếu có).
3. **Cách chia tập:** có sử dụng stratified split hay không, random seed là bao nhiêu, và quy trình chia chính xác.
4. **Cách tính class weights:** công thức cụ thể và tập dữ liệu dùng để tính trọng số.
5. **Phần cứng đầy đủ:** RAM hệ thống, CPU và các phiên bản thư viện chính xác nếu cần lập bảng môi trường thực nghiệm.
6. **Thời gian huấn luyện:** thời gian mỗi epoch và tổng thời gian cho từng mô hình nếu có log.
7. **Các hình ảnh/biểu đồ:** biểu đồ loss, accuracy, F1 và confusion matrix cần lấy trực tiếp từ thư mục `results` để chèn vào báo cáo.
8. **Giao diện ứng dụng:** Streamlit mới là kế hoạch tiếp theo tại thời điểm tổng hợp tài liệu này, không nên mô tả như chức năng đã hoàn thành.
9. **Đánh giá Model 1 và Model 2 trên Test:** hiện không có bộ kết quả Test chính thức đầy đủ để đưa vào bảng so sánh cuối cùng. Kết quả Test sớm của Model 1 không nên dùng làm so sánh chính thức.

---

# 14. Tóm tắt ngắn gọn để giới thiệu đề tài

Đề tài xây dựng hệ thống phân loại cảm xúc cho bình luận tiếng Việt trên mạng xã hội bằng mô hình PhoBERT. Dữ liệu sau làm sạch gồm 6.920 mẫu, được chia thành ba tập Train (5.542 mẫu), Validation (686 mẫu) và Test (692 mẫu), với bảy nhãn cảm xúc: Anger, Disgust, Enjoyment, Fear, Other, Sadness và Surprise. Văn bản được phân đoạn từ bằng VnCoreNLP trước khi đưa vào PhoBERT tokenizer với độ dài tối đa 192 token.

Đề tài thực nghiệm bốn cấu hình gồm Frozen PhoBERT, Weighted Frozen PhoBERT, Partial Fine-tuning PhoBERT và Weighted Partial Fine-tuning PhoBERT. Các mô hình được huấn luyện trong 5 epoch với AdamW, weight decay 0,01, gradient clipping 1,0 và linear learning rate scheduler có warmup ratio 10%. Với các mô hình fine-tuning một phần, hai lớp Encoder cuối được mở khóa.

Model 4 – Weighted Partial Fine-tuning PhoBERT đạt kết quả tốt nhất trên Validation với Accuracy 0,6006 và Macro F1 0,5605, nên được lựa chọn làm mô hình suy luận. Trên tập Test gồm 692 mẫu, Model 4 đạt Accuracy 0,6127, Macro Precision 0,5989, Macro Recall 0,5805, Macro F1 0,5879 và Weighted F1 0,6108. Pipeline suy luận đã được xây dựng và kiểm thử bằng terminal, có khả năng nhận bình luận, dự đoán một trong bảy nhãn và trả về xác suất từng lớp. Giao diện Streamlit là bước phát triển tiếp theo.

---

**Kết thúc tài liệu.**
"""
