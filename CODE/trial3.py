import cv2
import time
import gspread
from google.oauth2.service_account import Credentials
from ultralytics import YOLO
import easyocr

# ---------------- CONFIG ----------------
CAMERA_INDEX = 0
CREDENTIALS_FILE = r"C:\Users\dell\Desktop\MAJOR1\emission-checker-462b5386a206.json"
GSHEET_NAME = "Emission Checker"
GSHEET_TAB = "data"
# ----------------------------------------

# --- Google Sheets setup ---
scopes = ["https://www.googleapis.com/auth/spreadsheets",
          "https://www.googleapis.com/auth/drive"]
creds = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=scopes)
client = gspread.authorize(creds)
sheet = client.open(GSHEET_NAME).worksheet(GSHEET_TAB)

# --- YOLO and OCR setup ---
model = YOLO("yolov8n.pt")  # Use your custom model if trained for number plates
reader = easyocr.Reader(['en'])

detected_plates = set()

# --- Helper function ---
def upload_to_gsheet(text):
    """Uploads detected text to Google Sheets"""
    try:
        sheet.append_row([text, time.strftime("%Y-%m-%d %H:%M:%S")])
        print(f"✅ Uploaded to Google Sheets: {text}")
    except Exception as e:
        print("⚠️ Google Sheets append failed:", e)

# --- Main ---
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return

    print("🚗 Live Number Plate Detection Started — Press 'q' to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf < 0.5:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                roi = frame[y1:y2, x1:x2]

                ocr_result = reader.readtext(roi)
                for (_, text, _) in ocr_result:
                    clean_text = text.strip().upper()

                    if clean_text and clean_text not in detected_plates:
                        detected_plates.add(clean_text)
                        upload_to_gsheet(clean_text)

                        # Draw bounding box and text
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, clean_text, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("Live Number Plate Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("🛑 Detection stopped.")


if __name__ == "__main__":
    main()
