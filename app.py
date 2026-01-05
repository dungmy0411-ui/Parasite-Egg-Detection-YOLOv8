import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import tempfile
import time

# --- 1. CẤU HÌNH TRANG WEB (PHẢI Ở DÒNG ĐẦU TIÊN) ---
st.set_page_config(
    page_title="Parasite AI - Hệ Thống Soi Ký Sinh Trùng",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. CSS "MAKEUP" CHO GIAO DIỆN CHUYÊN NGHIỆP ---
st.markdown("""
<style>
    /* 1. Ẩn menu mặc định của Streamlit */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* 2. Tùy chỉnh Tiêu đề chính */
    .main-title {
        font-size: 3rem;
        color: #2E86C1; /* Màu xanh y tế */
        text-align: center;
        font-weight: 700;
        margin-bottom: 10px;
    }
    .sub-title {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 30px;
    }

    /* 3. Làm đẹp nút bấm */
    div.stButton > button:first-child {
        background-color: #2E86C1;
        color: white;
        font-size: 18px;
        font-weight: bold;
        border-radius: 10px;
        padding: 10px 24px;
        width: 100%;
        border: none;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: 0.3s;
    }
    div.stButton > button:first-child:hover {
        background-color: #1B4F72;
        transform: scale(1.02);
    }

    /* 4. Khung kết quả */
    .result-box {
        background-color: #f0f8ff;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #2E86C1;
    }
</style>
""", unsafe_allow_html=True)

# --- 3. HEADER (TIÊU ĐỀ) ---
st.markdown('<div class="main-title">🔬 PARASITE AI DETECTION</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Hệ thống hỗ trợ chẩn đoán hình ảnh trứng giun sán bằng Trí tuệ nhân tạo</div>', unsafe_allow_html=True)

# --- 4. SIDEBAR (CÀI ĐẶT) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3050/3050523.png", width=100) # Icon kính hiển vi
    st.title("⚙️ Bảng Điều Khiển")
    
    st.info("Phiên bản: Kaggle Stable (v1.0)")
    
    # Gom nhóm cài đặt Model
    with st.expander("🎛️ Tham số Mô hình (Model)", expanded=True):
        model_path = "kaggle_best.pt" # Đảm bảo file này đúng tên
        conf_threshold = st.slider("Độ tin cậy (Confidence)", 0.0, 1.0, 0.25, 0.05)
        iou_threshold = st.slider("Ngưỡng chồng lấp (IoU)", 0.0, 1.0, 0.45, 0.05)

    # Gom nhóm cài đặt Xử lý ảnh
    with st.expander("✨ Xử lý Nâng cao (Image only)", expanded=False):
        st.caption("Chỉ áp dụng cho chế độ Ảnh tĩnh")
        use_clahe = st.checkbox("Bật CLAHE (Cân bằng sáng)", value=False)
        use_sharpen = st.checkbox("Bật Sharpen (Làm nét)", value=False)
        use_tta = st.checkbox("Bật TTA (Tăng cường)", value=False)
        use_sahi = st.checkbox("Bật SAHI (Chia để trị)", value=True)
        
        if use_sahi:
            slice_size = st.select_slider("Kích thước mảnh cắt", options=[320, 416, 512, 640], value=512)
            overlap_ratio = st.slider("Tỷ lệ chồng lấn", 0.0, 0.5, 0.2)

    st.markdown("---")
    st.caption("© 2024 Parasite AI Project")

# --- 5. HÀM XỬ LÝ (LOGIC CŨ) ---
@st.cache_resource
def load_model(path):
    return YOLO(path)

def apply_clahe(image_np):
    lab = cv2.cvtColor(image_np, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl,a,b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

def apply_sharpening(image_np):
    kernel = np.array([[0, -1, 0], [-1, 5,-1], [0, -1, 0]])
    return cv2.filter2D(image_np, -1, kernel)

# Tải model
try:
    model = load_model(model_path)
except Exception as e:
    st.error(f"❌ Lỗi: Không tìm thấy file '{model_path}'. Hãy kiểm tra lại thư mục dự án.")
    st.stop()

# --- 6. GIAO DIỆN CHÍNH (SỬ DỤNG TABS) ---
tab_image, tab_video, tab_webcam = st.tabs(["📸 Phân tích Ảnh", "🎥 Phân tích Video", "📷 Webcam Live"])

# === TAB 1: ẢNH TĨNH ===
with tab_image:
    col_upload, col_preview = st.columns([1, 2])
    
    with col_upload:
        st.markdown("### 1. Tải ảnh lên")
        uploaded_file = st.file_uploader("Chọn ảnh kính hiển vi (JPG, PNG)...", type=['jpg', 'png', 'jpeg'])
        
        if uploaded_file:
            # Xử lý ảnh
            image_pil = Image.open(uploaded_file).convert("RGB")
            image_np = np.array(image_pil)
            processed_image = image_np.copy()
            if use_clahe: processed_image = apply_clahe(processed_image)
            if use_sharpen: processed_image = apply_sharpening(processed_image)
            
            # Nút chạy
            st.markdown("### 2. Hành động")
            run_btn = st.button("🚀 BẮT ĐẦU PHÂN TÍCH", key="btn_img")

    with col_preview:
        if uploaded_file:
            st.image(image_pil, caption="Ảnh gốc", use_container_width=True)

    # KẾT QUẢ
    if uploaded_file and run_btn:
        st.divider()
        st.markdown("### 🔍 Kết quả Phân tích")
        
        with st.spinner("AI đang soi kỹ từng chi tiết..."):
            object_counts = {}
            result_image_pil = None
            
            # Logic SAHI/YOLO cũ
            if use_sahi:
                try:
                    from sahi import AutoDetectionModel
                    from sahi.predict import get_sliced_prediction
                    from sahi.utils.cv import visualize_object_predictions
                    
                    detection_model = AutoDetectionModel.from_pretrained(
                        model_type='yolov8',
                        model_path=model_path,
                        confidence_threshold=conf_threshold,
                        device="cpu"
                    )
                    
                    result_sahi = get_sliced_prediction(
                        processed_image,
                        detection_model,
                        slice_height=slice_size,
                        slice_width=slice_size,
                        overlap_height_ratio=overlap_ratio,
                        overlap_width_ratio=overlap_ratio,
                        postprocess_match_threshold=iou_threshold
                    )
                    
                    for pred in result_sahi.object_prediction_list:
                        name = pred.category.name
                        object_counts[name] = object_counts.get(name, 0) + 1
                        
                    vis_res = visualize_object_predictions(
                        processed_image,
                        object_prediction_list=result_sahi.object_prediction_list,
                        rect_th=2, text_size=0.6, text_th=2
                    )
                    result_image_pil = Image.fromarray(vis_res["image"])
                except Exception as e:
                    st.error(f"Lỗi SAHI: {e}")
            else:
                results = model.predict(processed_image, conf=conf_threshold, iou=iou_threshold, augment=use_tta)
                res = results[0]
                result_image_pil = Image.fromarray(res.plot()[..., ::-1])
                for box in res.boxes:
                    name = model.names[int(box.cls[0])]
                    object_counts[name] = object_counts.get(name, 0) + 1

            # Hiển thị kết quả đẹp
            c_res1, c_res2 = st.columns([2, 1])
            with c_res1:
                st.image(result_image_pil, caption="Ảnh đã khoanh vùng", use_container_width=True)
            with c_res2:
                st.markdown('<div class="result-box">', unsafe_allow_html=True)
                st.subheader("📊 Thống kê số lượng")
                if object_counts:
                    total = sum(object_counts.values())
                    st.metric("Tổng phát hiện", total)
                    st.write("---")
                    for k, v in object_counts.items():
                        st.write(f"🪱 **{k.capitalize()}**: {v}")
                else:
                    st.warning("Không tìm thấy ký sinh trùng.")
                st.markdown('</div>', unsafe_allow_html=True)

# === TAB 2: VIDEO ===
with tab_video:
    st.info("ℹ️ Chế độ Video được tối ưu tốc độ (Tự động tắt SAHI & TTA)")
    uploaded_video = st.file_uploader("Tải video lên (mp4, avi)...", type=['mp4', 'avi', 'mov'])
    
    if uploaded_video:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())
        vf = cv2.VideoCapture(tfile.name)
        
        stframe = st.empty()
        
        while vf.isOpened():
            ret, frame = vf.read()
            if not ret: break
            results = model.predict(frame, conf=conf_threshold, iou=iou_threshold)
            res_plotted = results[0].plot()
            stframe.image(res_plotted, channels="BGR", use_container_width=True)
        vf.release()

# === TAB 3: WEBCAM ===
with tab_webcam:
    col_cam, col_info = st.columns([3, 1])
    with col_info:
        st.warning("Yêu cầu quyền truy cập Camera")
        st.caption("Thích hợp cho Demo trực tiếp hoặc kết nối Camera kính hiển vi.")
    
    with col_cam:
        img_file_buffer = st.camera_input("Chụp ảnh từ Webcam")
        
        if img_file_buffer is not None:
            bytes_data = img_file_buffer.getvalue()
            cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
            
            with st.spinner("Đang soi..."):
                # Webcam nên chạy nhanh, tắt SAHI mặc định
                results = model.predict(cv2_img, conf=conf_threshold, iou=iou_threshold)
                res_plotted = results[0].plot()
                
                # Chuyển BGR -> RGB
                res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
                st.image(res_rgb, caption="Kết quả Webcam", use_container_width=True)