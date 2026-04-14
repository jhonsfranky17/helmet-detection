import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
from ultralytics import YOLO

st.set_page_config(page_title="Helmet Detection", page_icon="🪖", layout="wide")
st.title("🪖 Helmet Detection for Road Safety")
st.markdown("Upload an image or video, or use your webcam to detect helmets.")

with st.sidebar:
    st.header("Settings")
    confidence = st.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
    
    @st.cache_resource
    def load_model():
        model_path = "weights/best.pt"
        if not os.path.exists(model_path):
            st.error(f"Model not found at {model_path}. Please place your trained model in the 'weights' folder.")
            return None
        return YOLO(model_path)
    
    model = load_model()
    if model:
        st.success("✅ Model loaded")
        st.metric("Model", "YOLOv8s")
        st.metric("Classes", "helmet, no_helmet, no_person")
        st.metric("mAP50", "99.5%")

tab1, tab2, tab3 = st.tabs(["📷 Image", "🎥 Video", "📹 Webcam"])

def run_detection(image, model, conf):
    results = model(image, conf=conf)
    annotated = results[0].plot()
    detections = []
    for r in results:
        if r.boxes is not None:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf_val = float(box.conf[0])
                name = model.names[cls]
                detections.append({"class": name, "confidence": conf_val})
    return annotated, detections

with tab1:
    uploaded = st.file_uploader("Choose an image", type=["jpg","jpeg","png"])
    if uploaded and model:
        img = Image.open(uploaded)
        img_np = np.array(img)
        col1, col2 = st.columns(2)
        with col1:
            st.image(img, caption="Original")
        with col2:
            with st.spinner("Detecting..."):
                annotated, detections = run_detection(img_np, model, confidence)
            st.image(annotated, caption="Detection", channels="BGR")
        if detections:
            st.write("**Detections:**")
            for d in detections:
                st.write(f"- {d['class']}: {d['confidence']:.2%}")
            no_helmet = sum(1 for d in detections if d['class'] == 'no_helmet')
            if no_helmet > 0:
                st.error(f"⚠️ Alert: {no_helmet} person(s) without helmet detected!")
        else:
            st.info("No objects detected.")

with tab2:
    video_file = st.file_uploader("Upload a video", type=["mp4","avi","mov"])
    if video_file and model:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(video_file.read())
        video_path = tfile.name
        st.video(video_path)
        if st.button("Process Video"):
            cap = cv2.VideoCapture(video_path)
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
            out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
            progress = st.progress(0)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_count = 0
            violations = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                results = model(frame, conf=confidence)
                annotated_frame = results[0].plot()
                out.write(annotated_frame)
                for r in results:
                    if r.boxes:
                        for box in r.boxes:
                            if model.names[int(box.cls[0])] == 'no_helmet':
                                violations += 1
                frame_count += 1
                progress.progress(frame_count / total)
            cap.release()
            out.release()
            st.success(f"Processing complete. Frames: {frame_count}, No-helmet violations: {violations}")
            with open(out_path, 'rb') as f:
                st.video(f.read())
            os.unlink(video_path)
            os.unlink(out_path)

with tab3:
    st.markdown("Click **Start** to use your webcam.")
    if st.button("Start Webcam"):
        cap = cv2.VideoCapture(0)
        placeholder = st.empty()
        stop = st.button("Stop")
        while cap.isOpened() and not stop:
            ret, frame = cap.read()
            if not ret:
                break
            results = model(frame, conf=confidence)
            annotated = results[0].plot()
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            placeholder.image(annotated_rgb, channels="RGB")
        cap.release()
        cv2.destroyAllWindows()