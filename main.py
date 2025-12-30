import cv2
import os
import numpy as np
import csv
from datetime import datetime
import streamlit as st
import io

if "attendance_logs" not in st.session_state:
    st.session_state.attendance_logs = []

st.markdown(
    """
    <style>
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    </style>
    """,
    unsafe_allow_html=True
)


st.set_page_config(
    page_title="Smart Attendance",
    page_icon="📸",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.sidebar.title("⚙️ Control Panel")
st.sidebar.markdown("### Smart Attendance System")

mode = st.sidebar.radio(
    "Select Mode",
    ["📋 Attendance Mode", "➕ Register New Person"]
)

st.markdown(
    """
    <h1 style='text-align: center; color: #00FFAA;'>
    📸 Smart Attendance System
    </h1>
    <p style='text-align: center; font-size:18px;'>
    AI-powered face recognition for seamless attendance
    </p>
    <hr>
    """,
    unsafe_allow_html=True
)


ATTENDANCE_DIR = "data/attendance"
if not os.path.exists(ATTENDANCE_DIR):
    os.makedirs(ATTENDANCE_DIR)

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(
    "haarcascades/haarcascade_frontalface_default.xml"
)

def mark_attendance(name):
    date_str = datetime.now().strftime("%Y-%m-%d")
    file_path = f"{ATTENDANCE_DIR}/{date_str}.csv"

    # If file doesn't exist, create and add header
    if not os.path.isfile(file_path):
        with open(file_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Time"])

    # Check if already marked
    with open(file_path, 'r', newline='') as f:
        reader = csv.reader(f)
        for row in reader:
            if row and row[0] == name:
                return  # already marked

    # Mark attendance
        # Mark attendance
    with open(file_path, 'a', newline='') as f:
        writer = csv.writer(f)
        time_str = datetime.now().strftime("%H:%M:%S")
        writer.writerow([name, time_str])

    # Add to live UI logs
    st.session_state.attendance_logs.insert(
        0, f"🟢 {name} marked present at {time_str}"
    )

def render_logs():
    with log_placeholder:
        st.markdown("### 📋 Live Attendance Logs")
        for log in st.session_state.attendance_logs[:5]:
            st.markdown(
                f"""
                <div style="
                    padding:12px;
                    margin-bottom:8px;
                    border-radius:10px;
                    background: linear-gradient(135deg, #1f4037, #0E1117);
                    box-shadow: 0 0 10px #00FFAA;
                    animation: fadeIn 0.6s ease-in-out;
                ">
                {log}
                </div>
                """,
                unsafe_allow_html=True
            )

def get_today_attendance_file():
    date_str = datetime.now().strftime("%Y-%m-%d")
    file_path = f"{ATTENDANCE_DIR}/{date_str}.csv"

    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            return f.read(), file_path
    return None, None


def capture_faces(person_name, num_images=20):
    save_path = os.path.join("data/faces", person_name)
    os.makedirs(save_path, exist_ok=True)

    cap = cv2.VideoCapture(0)
    count = 0

    st.info("Camera started. Look at the camera...")

    while count < num_images:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces_detected = face_cascade.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=5
        )

        for (x, y, w, h) in faces_detected:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))

            count += 1
            file_path = os.path.join(save_path, f"img_{count}.jpg")
            cv2.imwrite(file_path, face)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.imshow("Registering Face", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    st.success(f"Captured {count} images for {person_name}")


if mode == "➕ Register New Person":
    st.markdown("## 👤 Register New Person")

    with st.container():
        st.markdown(
            """
            <div style="
                padding:25px;
                border-radius:18px;
                background: linear-gradient(135deg, #0E1117, #1f4037);
                box-shadow: 0 0 25px #00FFAA;
            ">
            """,
            unsafe_allow_html=True
        )

        person_name = st.text_input("📝 Enter Person Name")

        if st.button("📸 Capture Face Images"):
            if person_name.strip() == "":
                st.error("⚠️ Name cannot be empty")
            else:
                st.info("🎥 Camera starting… Look straight 👀")
                capture_faces(person_name)
                st.success(f"✅ {person_name} registered successfully!")

        st.markdown("</div>", unsafe_allow_html=True)



# Path to faces
DATASET_PATH = "data/faces"

labels = {}
current_label = 0
faces = []
face_labels = []

# Read dataset
for person_name in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person_name)

    if not os.path.isdir(person_path):
        continue

    labels[current_label] = person_name

    for image_name in os.listdir(person_path):
        image_path = os.path.join(person_path, image_name)

        img = cv2.imread(image_path)
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces.append(gray)
        face_labels.append(current_label)

    current_label += 1

print("Training data prepared")

# Train LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(face_labels))

print("Training completed")

if mode == "📋 Attendance Mode":
    st.success("Attendance Mode Active")

    st.markdown("### 📊 Live Attendance Dashboard")
    col1, col2, col3 = st.columns(3)
    col1.metric("📅 Date", datetime.now().strftime("%d %b %Y"))
    col2.metric("⏰ Time", datetime.now().strftime("%H:%M:%S"))
    col3.metric("🟢 Status", "IDLE")
    st.markdown("### 📋 Live Attendance Logs")

    log_placeholder = st.empty()

    st.markdown("### ⬇️ Download Attendance")

    csv_data, csv_path = get_today_attendance_file()

    if csv_data:
        st.download_button(
            label="📥 Download Today's Attendance (CSV)",
            data=csv_data,
            file_name=os.path.basename(csv_path),
            mime="text/csv"
        )
    else:
        st.info("No attendance recorded yet for today.")


    start_camera = st.button("▶️ Start Camera")

    if start_camera:
        st.info("🎥 Camera started. Look at the camera window.")
        cap = cv2.VideoCapture(0)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detected_faces = face_cascade.detectMultiScale(
                gray_frame, scaleFactor=1.3, minNeighbors=5
            )

            for (x, y, w, h) in detected_faces:
                face_roi = gray_frame[y:y+h, x:x+w]
                face_roi = cv2.resize(face_roi, (200, 200))

                label, confidence = recognizer.predict(face_roi)
                name = labels.get(label, "Unknown")

                if name != "Unknown":
                    mark_attendance(name)
                    render_logs()

                if confidence > 80:
                    name = "Unknown"

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    name,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2
                )

            cv2.imshow("LBPH Face Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
