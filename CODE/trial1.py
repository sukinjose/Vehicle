import cv2
import re
import gspread
from google.oauth2.service_account import Credentials
from ultralytics import YOLO
import easyocr

# ---------------- CONFIG ----------------
CAMERA_INDEX = 0
GSHEET_ENABLED = True
GSHEET_NAME = "Emission Checker"
GSHEET_TAB = "data"
CREDENTIALS_FILE = r"C:\Users\dell\Desktop\MAJOR1\emission-checker-462b5386a206.json"
# ----------------------------------------

# Load YOLO model (for number plate detection)
yolo_model = YOLO("yolov8n.pt")

# EasyOCR reader
reader = easyocr.Reader(['en'])

# Google Sheets setup
detected_plates = set()
if GSHEET_ENABLED:
    scopes = ['https://www.googleapis.com/auth/spreadsheets',
              'https://www.googleapis.com/auth/drive']
    creds = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=scopes)
    client = gspread.authorize(creds)
    sheet = client.open(GSHEET_NAME).worksheet(GSHEET_TAB)

# --- Helper functions ---
def fix_ocr(text):
    corrections = {'0': 'O', '1': 'I', '5': 'S', '8': 'B'}
    return ''.join(corrections.get(c, c) for c in text)

def is_valid_plate(text):
    """Check if text matches Indian license plate pattern"""
    pattern = r'^[A-Z]{2}\d{1,2}[A-Z]{1,2}\d{3,4}$'
    return re.match(pattern, text) is not None

def append_to_gsheet(plate):
    if GSHEET_ENABLED:
        try:
            sheet.append_row([plate])
            print("✅ Stored in Google Sheets:", plate)
        except Exception as e:
            print("Google Sheets append failed:", e)

# --- Main ---
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO detection
        results = yolo_model(frame)
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                roi = frame[y1:y2, x1:x2]

                # OCR with EasyOCR
                ocr_result = reader.readtext(roi)
                for (bbox, text, prob) in ocr_result:
                    plate = fix_ocr(text.upper())
                    plate = ''.join(filter(str.isalnum, plate))  # keep only letters/numbers

                    if is_valid_plate(plate) and plate not in detected_plates:
                        detected_plates.add(plate)
                        print("🚗 Detected Plate:", plate)
                        append_to_gsheet(plate)

                        # draw rectangle and label
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, plate, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("License Plate Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
