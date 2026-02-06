import streamlit as st
import cv2
import numpy as np
import json
import os
import uuid
import av
import csv
import time
import pandas as pd
from datetime import datetime
from PIL import Image
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# Import local models
from models.face_detect import FaceDetector
from models.face_encoder import FaceEncoder

# Config
DATA_DIR = "data"
IMAGES_DIR = os.path.join(DATA_DIR, "images")
DB_FILE = os.path.join(DATA_DIR, "embeddings.json")
LOG_FILE = os.path.join(DATA_DIR, "attendance.csv")

# Ensure directories exist
os.makedirs(IMAGES_DIR, exist_ok=True)
if not os.path.exists(DB_FILE):
    with open(DB_FILE, 'w') as f:
        json.dump([], f)

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Name", "ID"])

# --- Singleton Logic for Models using Streamlit Cache ---
@st.cache_resource
def load_models():
    detector = FaceDetector()
    encoder = FaceEncoder()
    encoder.load_model()
    return detector, encoder

detector, encoder = load_models()

# --- Helper Functions ---

def load_database():
    try:
        with open(DB_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except:
        return []

def save_to_database(new_record):
    data = load_database()
    data.append(new_record)
    with open(DB_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def find_match(embedding, threshold=0.6):
    data = load_database()
    if not data:
        return None, 0.0

    best_match = None
    min_dist = 100.0 

    target_vec = np.array(embedding)

    for record in data:
        try:
            db_vec = np.array(record['embedding'])
            dot_product = np.dot(target_vec, db_vec)
            dist = 1.0 - dot_product
            
            if dist < min_dist:
                min_dist = dist
                best_match = record
        except:
            continue
    
    confidence = 1.0 - min_dist
    
    if confidence > 0.6: 
        return best_match, confidence
    else:
        return None, confidence

# --- Helper for unique checking (debounce) ---
def log_attendance_to_file(user_id, name):
    timestamp = datetime.now()
    date_str = timestamp.strftime("%Y-%m-%d")
    time_str = timestamp.strftime("%H:%M:%S")
    
    try:
        # Check if file exists to write header
        file_exists = os.path.exists(LOG_FILE)
        
        with open(LOG_FILE, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Thời Gian", "Tên Sinh Viên", "Mã SV", "Ngày"])
            
            writer.writerow([f"{date_str} {time_str}", name, user_id, date_str])
        print(f"Logged: {name} at {time_str}")
    except Exception as e:
        print(f"Error logging: {e}")

# --- Video Processor ---
# --- Video Processor ---
class VideoProcessor(VideoTransformerBase):
    def __init__(self):
        self.frame_count = 0 
        self.last_logged_dict = {} 
        self.lock_until = 0 
        self.last_success_name = ""
        
        # Anti-passby state
        self.current_candidate_id = None
        self.detection_start_time = 0
        self.required_hold_time = 2.0 # Seconds to hold (3s might be too long, 2s is good for intent)

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        self.frame_count += 1
        
        # Check global lock (delay 5s)
        if time.time() < self.lock_until:
             h, w, c = img.shape
             overlay = img.copy()
             cv2.rectangle(overlay, (0, h-100), (w, h), (0, 0, 0), -1)
             cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
             cv2.putText(img, f"CHECK-IN OK: {self.last_success_name}", (50, h-60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
             remaining = int(self.lock_until - time.time())
             cv2.putText(img, f"Vui long doi... {remaining}s", (50, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
             return av.VideoFrame.from_ndarray(img, format="bgr24")
        
        # Process every 3rd frame
        if self.frame_count % 3 == 0:
            faces = detector.detect(img)
            
            # Reset candidate if no faces
            if faces is None or len(faces) == 0:
                self.current_candidate_id = None
                self.detection_start_time = 0
            
            else:
                 # Only process the largest face for check-in
                 faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
                 x, y, w, h = faces[0]
                 
                 cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
                 
                 if w > 50 and h > 50:
                    face_crop = img[y:y+h, x:x+w]
                    embedding = encoder.encode(face_crop)
                    
                    if embedding is not None:
                        match, conf = find_match(embedding)
                        
                        if match:
                            pid = match['id']
                            name = match['name']
                            
                            # Check if this person is already the candidate
                            if pid == self.current_candidate_id:
                                # Update hold time
                                held_duration = time.time() - self.detection_start_time
                                progress = min(1.0, held_duration / self.required_hold_time)
                                
                                # Draw Loading Bar above head
                                bar_w = int(w * progress)
                                cv2.rectangle(img, (x, y-20), (x+w, y-10), (100, 100, 100), -1)
                                cv2.rectangle(img, (x, y-20), (x+bar_w, y-10), (0, 255, 255), -1)
                                
                                if progress >= 1.0:
                                    # SUCCESS!
                                    log_attendance_to_file(pid, name)
                                    self.lock_until = time.time() + 5
                                    self.last_success_name = name
                                    # Reset
                                    self.current_candidate_id = None
                                    self.detection_start_time = 0
                                else:
                                    # Show status
                                    cv2.putText(img, f"Giu yen... {int(progress*100)}%", (x, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                            
                            else:
                                # New candidate logic
                                self.current_candidate_id = pid
                                self.detection_start_time = time.time()
                                
                        else:
                             # Unknown face -> Reset
                             self.current_candidate_id = None
                             cv2.putText(img, "Khong xac dinh", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


        return av.VideoFrame.from_ndarray(img, format="bgr24")

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- UI Layout ---
st.set_page_config(page_title="Hệ Thống Điểm Danh", layout="wide", page_icon="🎓")

st.markdown("""
<style>
    .main-header {
        font-size: 1.5rem; 
        color: #4CAF50; 
        text-align: center; 
        font-weight: bold;
        margin-bottom: 20px;
    }
    div.block-container {padding-top: 1rem;}
    
    /* Hide Streamlit Header/Footer/Menu */
    header {visibility: hidden;}
    [data-testid="stToolbar"] {visibility: hidden;}
    [data-testid="stDecoration"] {visibility: hidden;}
    [data-testid="stHeader"] {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🎓 HỆ THỐNG ĐIỂM DANH LỚP HỌC</div>', unsafe_allow_html=True)

# Merge Check-in and History for a better Dashboard feel
tab1, tab2, tab3 = st.tabs(["� Điểm Danh & Giám Sát", "➕ Đăng Ký Mới", "💾 Cơ Sở Dữ Liệu"])

# === TAB 1: DASHBOARD (Check-in + Log) ===
with tab1:
    # Use 2 columns: Left for Camera, Right for Recent Log
    col_cam, col_list = st.columns([5, 3], gap="medium")
    
    with col_cam:
        st.info("📷 **Camera Check-in**")
        webrtc_streamer(
            key="streamer",
            video_processor_factory=VideoProcessor,
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            media_stream_constraints={"video": True, "audio": False},
        )
    
    with col_list:
        @st.fragment(run_every=3) # Auto-refresh every 3s independent of the rest of the app
        def show_attendance_list():
            st.warning("📋 **Nhật Ký Hôm Nay**")
            
            # Manual refresh button is still useful for immediate force
            if st.button("🔄 Cập Nhật Ngay"):
                st.cache_data.clear()
                
            if os.path.exists(LOG_FILE):
                try:
                    # Read without header to handle mixed formats manually
                    df = pd.read_csv(LOG_FILE, header=None, on_bad_lines='skip')
                    
                    if not df.empty:
                        # Logic to standardize columns
                        if str(df.iloc[0,0]) in ["Timestamp", "Thời Gian"]:
                            df = df.iloc[1:] 
                            
                        clean_data = []
                        for index, row in df.iterrows():
                            try:
                                t_str = str(row[0])
                                name = str(row[1])
                                pid = str(row[2]) if len(row) > 2 else ""
                                clean_data.append({"Thời Gian": t_str, "Tên Sinh Viên": name, "Mã SV": pid})
                            except:
                                continue
                                
                        display_df = pd.DataFrame(clean_data)
                        
                        # Filter Today
                        today_str = datetime.now().strftime("%Y-%m-%d")
                        display_df = display_df[display_df["Thời Gian"].str.contains(today_str, na=False)]
                        
                        display_df = display_df.iloc[::-1] 
                        
                        st.dataframe(display_df, use_container_width=True, height=500, hide_index=True)
                    else:
                        st.caption("Chưa có lượt check-in nào.")
                except Exception as e:
                     st.error(f"Lỗi: {e}")
            else:
                st.caption("Chưa có dữ liệu.")
        
        # Call the self-refreshing fragment
        show_attendance_list()

# === TAB 2: REGISTER ===
with tab2:
    st.markdown("### ➕ Đăng Ký Sinh Viên")
    
    with st.container(border=True):
        col_input, col_cam = st.columns([1, 1], gap="large")
        
        # Initialize variable first
        reg_img_array = None

        # Process Camera/Upload FIRST so data is available for the button
        with col_cam:
            st.markdown("#### 2. Ảnh Khuôn Mặt")
            reg_source = st.radio("Nguồn ảnh:", ["📷 Chụp Trực Tiếp", "📂 Tải Ảnh Lên"], horizontal=True, label_visibility="collapsed")
            
            if "Chụp" in reg_source:
                reg_img_file = st.camera_input("Camera", label_visibility="hidden")
                if reg_img_file:
                    file_bytes = np.asarray(bytearray(reg_img_file.read()), dtype=np.uint8)
                    reg_img_array = cv2.imdecode(file_bytes, 1)
            else:
                reg_img_file = st.file_uploader("Upload", type=['jpg', 'png', 'jpeg'], label_visibility="hidden")
                if reg_img_file:
                    file_bytes = np.asarray(bytearray(reg_img_file.read()), dtype=np.uint8)
                    reg_img_array = cv2.imdecode(file_bytes, 1)
                    st.image(reg_img_array, channels="BGR", caption="Ảnh đã chọn", width=250)

        # Process Inputs & Button SECOND
        with col_input:
            st.markdown("#### 1. Thông Tin Cá Nhân")
            name_input = st.text_input("Họ và Tên", placeholder="Nhập tên đầy đủ...")
            student_id_input = st.text_input("Mã Sinh Viên", placeholder="Ví dụ: SV2024001")
            
            st.info("ℹ️ Nhập chính xác tên và mã sinh viên để hệ thống ghi nhận đúng.")
            
            st.write("")
            st.write("")
            
            # Button is visually in col1 but logically runs after col2 data
            if st.button("💾 LƯU DỮ LIỆU SINH VIÊN", type="primary", use_container_width=True):
                if not name_input:
                    st.warning("⚠️ Vui lòng nhập tên sinh viên!")
                elif reg_img_array is None:
                    st.warning("⚠️ Vui lòng cung cấp hình ảnh!")
                else:
                    with st.spinner("Đang phân tích khuôn mặt..."):
                        faces = detector.detect(reg_img_array)
                        if faces is None:
                            st.error("❌ Không tìm thấy khuôn mặt nào rõ ràng. Vui lòng chụp lại!")
                        else:
                            # Sort largery face
                            faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
                            x, y, w, h = faces[0]
                            face_crop = reg_img_array[y:y+h, x:x+w]
                            
                            embedding = encoder.encode(face_crop)
                            
                            if embedding is None:
                                st.error("❌ Ảnh không đạt chất lượng để trích xuất đặc trưng.")
                            else:
                                # Use provided ID or generate simplified one
                                u_id = student_id_input if student_id_input else str(uuid.uuid4())[:8]
                                # Clean ID
                                u_id = "".join(x for x in u_id if x.isalnum() or x in "-_")
                                
                                # Save Image
                                clean_name = "".join(x for x in name_input if x.isalnum() or x in " _-")
                                fname = f"{clean_name}_{u_id}.jpg"
                                fpath = os.path.join(IMAGES_DIR, fname)
                                cv2.imwrite(fpath, reg_img_array)
                                
                                record = {
                                    "id": u_id,
                                    "name": name_input,
                                    "image_path": fpath,
                                    "embedding": embedding.tolist(),
                                    "created_at": datetime.now().isoformat()
                                }
                                
                                save_to_database(record)
                                st.success(f"✅ Đã thêm sinh viên: **{name_input}**")

# === TAB 3: DATA ===
with tab3:
    st.markdown("### 💾 Cơ Sở Dữ Liệu Khuôn Mặt")
    db_data = load_database()
    st.metric("Tổng số sinh viên đã đăng ký", len(db_data))
    
    cols = st.columns(5)
    for idx, item in enumerate(db_data):
        with cols[idx % 5]:
            if os.path.exists(item['image_path']):
                st.image(item['image_path'], use_container_width=True)
            st.caption(f"**{item['name']}**\n{item['id']}")
