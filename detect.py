import streamlit as st
import tempfile
import cv2
from ultralytics import YOLO
import time

st.set_page_config(page_title="YOLO Video Detection", layout="wide")
st.title("Deteksi Penggunaan Helm Oleh Pengemudi")

# setting
st.sidebar.header("⚙️ Pengaturan")

# up model pengemudi
model_pengemudi = st.sidebar.file_uploader(
    "Upload model pengemudi", type=["pt"]
)

# up model helm
model_helm = st.sidebar.file_uploader(
    "Upload model helm", type=["pt"]
)

# up video
video_file = st.sidebar.file_uploader(
    "Upload Video", type=["mp4", "mov"]
)

# set confidence
confidence = st.sidebar.slider(
    "Confidence Threshold", 0.1, 1.0, 0.25, 0.05
)

# set IoU
IoU = st.sidebar.slider(
    "IoU Threshold", 0.1, 1.0, 0.7, 0.05
)

run_button = st.sidebar.button("🚀 Run Detection")

if run_button:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as tmp_pengemudi:
        tmp_pengemudi.write(model_pengemudi.read())
        pengemudi_path = tmp_pengemudi.name

    model_pengemudi = YOLO(pengemudi_path)
    names = model_pengemudi.names
    
    if model_pengemudi is None:
        st.error("❌ Upload model pengemudi terlebih dahulu")
        st.stop()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as tmp_helm:
        tmp_helm.write(model_helm.read())
        helm_path = tmp_helm.name

    model_helm = YOLO(helm_path)
    names = model_helm.names
    
    if model_helm is None:
        st.error("❌ Upload model helm terlebih dahulu")
        st.stop()

    if video_file is None:
        st.warning("⚠️ Upload video")
        st.stop()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_video:
        tmp_video.write(video_file.read())
        video_path = tmp_video.name

    start = time.time()
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    progress = st.progress(0)
    processed = 0

    st.info("🔍 Processing video...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Deteksi pengemudi
        results_pengemudi = model_pengemudi(
            frame,
            conf=confidence,
            iou=IoU,
            verbose=False
        )

        if results_pengemudi[0].boxes is None:
            out.write(frame)
            continue

        for box in results_pengemudi[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # validasi bounding box
            if x2 <= x1 or y2 <= y1:
                continue

            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, "Pengemudi", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

            crop = frame[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            # Deteksi helm
            results_helm = model_helm(
                crop,
                conf=confidence,
                iou=IoU,
                verbose=False
            )

            if results_helm[0].boxes is None:
                continue

            for helm_box in results_helm[0].boxes:
                hx1, hy1, hx2, hy2 = map(int, helm_box.xyxy[0])
                cls = int(helm_box.cls[0])
                label = results_helm[0].names[cls]

                color = (0, 255, 0) if label.lower() == "helm" else (0, 0, 255)

                cv2.rectangle(
                    frame,
                    (x1 + hx1, y1 + hy1),
                    (x1 + hx2, y1 + hy2),
                    color, 2
                )
                cv2.putText(
                    frame, label,
                    (x1 + hx1, y1 + hy1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                )

        out.write(frame)
        processed += 1
        progress.progress(processed / frame_count)

    cap.release()
    out.release()

    elapsed_time = time.time() - start
    fps = frame_count / elapsed_time
    st.write(f"⏱️ Waktu pemrosesan: {elapsed_time:.2f} detik")
    st.write(f"FPS: {fps:.2f}")

    st.success("🎉 Detection finished!")

    st.download_button(
        "⬇️ Download Result Video",
        data=open(output_path, "rb"),
        file_name="hasil.mp4",
        mime="video/mp4"
)