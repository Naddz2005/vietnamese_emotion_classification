
import streamlit as st
import pandas as pd
from datetime import datetime
from inference import predict_emotion


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Vietnamese Emotion AI",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("💬 Emotion AI")

    st.caption("Vietnamese Emotion Classification")

    st.divider()

    st.subheader("📌 Giới thiệu")

    st.write(
        """
        Hệ thống phân loại cảm xúc từ bình luận
        tiếng Việt trên mạng xã hội bằng mô hình
        học sâu PhoBERT.
        """
    )

    st.divider()

    st.subheader("🤖 Thông tin mô hình")

    st.markdown("""
    - **Model:** PhoBERT Base
    - **Architecture:** RoBERTa
    - **Fine-tuning:** Partial Fine-tuning
    - **Trainable layers:** 2 lớp Encoder cuối
    - **Loss:** Weighted Cross Entropy
    - **Classes:** 7 nhóm cảm xúc
    """)

    st.divider()

    st.subheader("🎭 Nhóm cảm xúc")

    st.markdown("""
    - 😠 Anger
    - 🤢 Disgust
    - 😄 Enjoyment
    - 😨 Fear
    - 💬 Other
    - 😢 Sadness
    - 😲 Surprise
    """)

    st.divider()

    st.caption(
        "Powered by PhoBERT | PyTorch | Streamlit"
    )

# ==========================================
# INITIALIZE PREDICTION HISTORY
# ==========================================

if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []

# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>
    /* Sidebar background */
        [data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 1px solid #e5eaf3;
        }

    /* Sidebar text */
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #1e293b;
    }
    /* Main background */
    .stApp {
        background-color: #f5f7fb;
    }

    .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Header */
    .hero {
        background: linear-gradient(120deg, #2563eb, #7c3aed);
        padding: 38px;
        border-radius: 20px;
        color: white;
        margin-bottom: 28px;
        box-shadow: 0 8px 25px rgba(37, 99, 235, 0.18);
    }

    .hero h1 {
        color: white;
        font-size: 32px;
        font-weight: 800;
        margin-bottom: 12px;
    }

    .hero p {
        color: #e8eaff;
        font-size: 16px;
        margin-bottom: 0;
    }

    .section-title {
        color: #1e293b;
        font-size: 23px;
        font-weight: 750;
        margin-top: 15px;
        margin-bottom: 18px;
    }

    /* Emotion cards */
    .emotion-card {
        background: white;
        border: 1px solid #e5eaf3;
        border-radius: 14px;
        padding: 18px 10px;
        text-align: center;
        min-height: 115px;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
    }

    .emotion-icon {
        font-size: 28px;
        margin-bottom: 7px;
    }

    .emotion-name {
        color: #1e293b;
        font-size: 15px;
        font-weight: 700;
    }

    .emotion-vn {
        color: #64748b;
        font-size: 13px;
        margin-top: 3px;
    }

    /* Input area */
    .input-card {
        background: white;
        border: 1px solid #e5eaf3;
        border-radius: 18px;
        padding: 25px;
        box-shadow: 0 4px 15px rgba(15, 23, 42, 0.04);
    }

    /* Result card */
    .result-card {
        background: white;
        border: 1px solid #e5eaf3;
        border-radius: 18px;
        padding: 25px;
        box-shadow: 0 4px 15px rgba(15, 23, 42, 0.04);
        margin-top: 15px;
    }

    .result-label {
        color: #64748b;
        font-size: 14px;
        font-weight: 600;
    }

    .result-emotion {
        color: #2563eb;
        font-size: 29px;
        font-weight: 800;
        margin-top: 8px;
    }

    .confidence-number {
        color: #2563eb;
        font-size: 34px;
        font-weight: 800;
        margin-top: 8px;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: 13px;
        padding-top: 25px;
    }

    /* Button */
    div.stButton > button {
        border-radius: 10px;
        min-height: 48px;
        font-weight: 700;
    }

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. EMOTION INFORMATION
# ==========================================

EMOTION_INFO = {
    "Anger": {
        "emoji": "😠",
        "vietnamese": "Tức giận"
    },
    "Disgust": {
        "emoji": "🤢",
        "vietnamese": "Ghê tởm"
    },
    "Enjoyment": {
        "emoji": "😄",
        "vietnamese": "Thích thú"
    },
    "Fear": {
        "emoji": "😨",
        "vietnamese": "Sợ hãi"
    },
    "Other": {
        "emoji": "💬",
        "vietnamese": "Khác"
    },
    "Sadness": {
        "emoji": "😢",
        "vietnamese": "Buồn bã"
    },
    "Surprise": {
        "emoji": "😲",
        "vietnamese": "Ngạc nhiên"
    }
}


# ==========================================
# 4. HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>💬 Vietnamese Emotion AI</h1>
    <p>
        HỆ THỐNG PHÂN LOẠI CẢM XÚC BÌNH LUẬN TIẾNG VIỆT
    </p>
    <p>
        Ứng dụng mô hình PhoBERT trong phân tích và nhận diện
        cảm xúc từ nội dung bình luận trên mạng xã hội.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 5. EMOTION CATEGORIES
# ==========================================

st.markdown(
    '<div class="section-title">🎭 7 nhóm cảm xúc được nhận diện</div>',
    unsafe_allow_html=True
)

emotion_columns = st.columns(4)

for i, (label, info) in enumerate(EMOTION_INFO.items()):

    with emotion_columns[i % 4]:

        st.markdown(f"""
        <div class="emotion-card">
            <div class="emotion-icon">{info['emoji']}</div>
            <div class="emotion-name">{label}</div>
            <div class="emotion-vn">{info['vietnamese']}</div>
        </div>
        """, unsafe_allow_html=True)


st.markdown("<br>", unsafe_allow_html=True)


# ==========================================
# 6. INPUT COMMENT
# ==========================================

def clear_input():
    st.session_state["comment_input"] = ""
    st.session_state.pop("prediction_result", None)

def clear_history():
    st.session_state["prediction_history"] = []

st.markdown(
    '<div class="section-title">✍️ Phân tích bình luận</div>',
    unsafe_allow_html=True
)

with st.container(border=True):

    comment = st.text_area(
        "Nhập nội dung bình luận tiếng Việt:",
        placeholder="Ví dụ: Hôm nay đội bóng của tôi thi đấu quá tuyệt vời!",
        height=130,
        key="comment_input"
    )

    col1, col2 = st.columns([3, 1])

    with col1:
        predict_button = st.button(
            "🔍 PHÂN LOẠI CẢM XÚC",
            type="primary",
            use_container_width=True
        )

    with col2:
        clear_button = st.button(
            "🗑️ XÓA NỘI DUNG",
            use_container_width=True,
            on_click=clear_input
        )



# ==========================================
# 8. PREDICTION
# ==========================================

if predict_button:

    if not comment.strip():

        st.warning("Vui lòng nhập nội dung bình luận!")

    else:

        try:

            with st.spinner("🤖 PhoBERT đang phân tích cảm xúc..."):

                result = predict_emotion(comment)

                st.session_state["prediction_result"] = {
                    "comment": comment,
                    "result": result
                }
                # Lưu lịch sử phân loại
                history_item = {
                    "comment": comment,
                    "emotion": result["predicted_label"],
                    "confidence": result["confidence"],
                    "time": datetime.now().strftime("%d/%m/%Y %H:%M:%S")
                }

                st.session_state["prediction_history"].insert(
                    0,
                    history_item
                )

        except ValueError as e:

            st.warning(str(e))

        except Exception as e:

            st.error(f"Đã xảy ra lỗi khi phân loại: {e}")


# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

if "prediction_result" in st.session_state:

    saved_data = st.session_state["prediction_result"]

    analyzed_comment = saved_data["comment"]
    result = saved_data["result"]

    predicted_label = result["predicted_label"]
    confidence = result["confidence"]
    probabilities = result["probabilities"]

    emotion = EMOTION_INFO[predicted_label]

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">📊 Kết quả phân tích</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):

        st.markdown("**💬 Bình luận được phân tích**")

        st.info(analyzed_comment)

        col1, col2 = st.columns(2)

        with col1:

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">CẢM XÚC DỰ ĐOÁN</div>
                    <div class="result-emotion">
                        {emotion['emoji']} {predicted_label}
                    </div>
                    <div style="color:#64748b;">
                        {emotion['vietnamese']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">ĐỘ TIN CẬY DỰ ĐOÁN</div>
                    <div class="confidence-number">
                        {confidence:.2f}%
                    </div>
                    <div style="color:#64748b;">
                        Confidence Score
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    # Probability chart
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">📈 Xác suất của 7 nhóm cảm xúc</div>',
        unsafe_allow_html=True
    )

    probability_df = pd.DataFrame({
        "Cảm xúc": list(probabilities.keys()),
        "Xác suất (%)": list(probabilities.values())
    })

    probability_df = probability_df.sort_values(
        by="Xác suất (%)",
        ascending=False
    )

    st.bar_chart(
        probability_df.set_index("Cảm xúc"),
        horizontal=True
    )

    # Probability table
    st.markdown(
        '<div class="section-title">📋 Chi tiết xác suất</div>',
        unsafe_allow_html=True
    )

    display_df = probability_df.copy()

    display_df["Xác suất (%)"] = display_df[
        "Xác suất (%)"
    ].map(lambda x: f"{x:.2f}%")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

# ==========================================
# 10. PREDICTION HISTORY
# ==========================================

st.markdown("<br>", unsafe_allow_html=True)

st.markdown(
    '<div class="section-title">🕘 Lịch sử phân loại</div>',
    unsafe_allow_html=True
)

history = st.session_state["prediction_history"]

if history:

    st.caption(
        f"Tổng số bình luận đã phân loại: {len(history)}"
    )

    history_df = pd.DataFrame(history)

    history_df = history_df.rename(columns={
        "comment": "Bình luận",
        "emotion": "Cảm xúc",
        "confidence": "Độ tin cậy (%)",
        "time": "Thời gian"
    })

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    st.button(
        "🗑️ XÓA LỊCH SỬ",
        on_click=clear_history,
        use_container_width=True
    )

else:

    st.info("Chưa có lịch sử phân loại. Hãy nhập bình luận để bắt đầu!")


# ==========================================
# 11. MODEL INFORMATION
# ==========================================

st.markdown("<br>", unsafe_allow_html=True)

st.markdown(
    '<div class="section-title">🤖 Thông tin mô hình</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Mô hình nền", "PhoBERT")

with col2:
    st.metric("Số nhóm cảm xúc", "7")

with col3:
    st.metric("Phương pháp", "Weighted Partial Fine-tuning")

st.markdown("""
<div class="footer">
    Vietnamese Emotion Classification System<br>
    Powered by PhoBERT | PyTorch | Streamlit
</div>
""", unsafe_allow_html=True)
