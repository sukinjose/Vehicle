import cv2
import re
import threading
import queue
import gspread
from google.oauth2.service_account import Credentials
from ultralytics import YOLO
import easyocr
from datetime import datetime

# ================= CONFIG =================
CAMERA_INDEX = 0
IMG_SIZE = 320              # VERY IMPORTANT for speed
CONF_THRES = 0.7            # High confidence to reduce OCR load
FRAME_SKIP = 3              # Process every 3rd frame

# CREDENTIALS_FILE = r"C:\Users\dell\Desktop\MAJOR1\emission-checker-462b5386a206.json"
CREDENTIALS_FILE = r"C:\Users\dell\Desktop\MAJOR1\emission-checker-462b5386a206.json"

GSHEET_NAME = "Emission Checker"
GSHEET_TAB = "data"
# =========================================

# ---------- Google Sheets Setup ----------
scopes = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive"
]
creds = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=scopes)
client = gspread.authorize(creds)
sheet = client.open(GSHEET_NAME).worksheet(GSHEET_TAB)

# ---------- YOLO & OCR ----------
model = YOLO("yolov8n.pt")      # BEST for Raspberry Pi 5
reader = easyocr.Reader(['en'], gpu=False)

# ---------- Queues & Memory ----------
upload_queue = queue.Queue()
detected_plates = set()

# ---------- Plate Validation ----------
def is_valid_indian_plate(text):
    pattern = r'^[A-Z]{2}\d{1,2}[A-Z]{1,2}\d{3,4}$'
    return re.match(pattern, text) is not None

# ---------- Google Sheets Worker ----------
def upload_worker():
    while True:
        plate = upload_queue.get()
        try:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            sheet.append_row([plate, timestamp])
            print(f"✅ Uploaded: {plate}")
        except Exception as e:
            print("⚠️ Upload failed:", e)
        upload_queue.task_done()

# Start upload thread
threading.Thread(target=upload_worker, daemon=True).start()

# ---------- MAIN ----------
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("❌ Camera not accessible")
        return

    print("🚗 Optimized Live Plate Detection Started (RPi 5)")
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        if frame_id % FRAME_SKIP != 0:
            continue

        # YOLO inference (CPU optimized)
        results = model(
            frame,
            imgsz=IMG_SIZE,
            conf=CONF_THRES,
            device="cpu",
            verbose=False
        )

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                roi = frame[y1:y2, x1:x2]
                if roi.size == 0:
                    continue

                # OCR (only when needed)
                ocr_result = reader.readtext(roi, detail=0)

                for text in ocr_result:
                    clean_text = ''.join(filter(str.isalnum, text.upper()))

                    if clean_text in detected_plates:
                        continue

                    if is_valid_indian_plate(clean_text):
                        detected_plates.add(clean_text)
                        upload_queue.put(clean_text)
                        print("🚘 Plate Detected:", clean_text)

        # ❌ NO cv2.imshow() → maximum speed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("🛑 Detection stopped")

# ---------- ENTRY POINT ----------
if __name__ == "__main__":
    main()
