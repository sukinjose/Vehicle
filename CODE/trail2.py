import gspread
from google.oauth2.service_account import Credentials

# --- CONFIG ---
CREDENTIALS_FILE = r"C:\Users\dell\Desktop\MAJOR1\emission-checker-462b5386a206.json"  # your credentials file
SHEET_NAME = "Emission Checker"
SHEET_TAB = "data"
# ---------------

# Setup Google Sheets connection
scopes = ["https://www.googleapis.com/auth/spreadsheets",
          "https://www.googleapis.com/auth/drive"]

creds = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=scopes)
client = gspread.authorize(creds)

# Open the sheet and tab
sheet = client.open(SHEET_NAME).worksheet(SHEET_TAB)

# --- TEST WRITE ---
plate = input("Enter vehicle number to upload: ").strip().upper()

sheet.append_row([plate])
print(f"✅ Successfully uploaded: {plate}")
