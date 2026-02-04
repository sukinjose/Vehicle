import cv2
import requests
import time

# Placeholder for the Colab streaming server's URL
# This will be updated once the Colab server is set up.
COLAB_SERVER_URL = "YOUR_COLAB_STREAM_URL_HERE"

# Initialize webcam
# Try different indices (0, 1, 2, ...) if 0 doesn't work
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print(f"Streaming frames to {COLAB_SERVER_URL}...")
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    # Encode frame to JPEG format
    # Using JPEG for efficiency in transmission
    _, img_encoded = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    img_bytes = img_encoded.tobytes()

    try:
        # Send the frame as an HTTP POST request
        # The 'files' parameter is convenient for sending binary data like images
        response = requests.post(COLAB_SERVER_URL, files={'frame': img_bytes})
        response.raise_for_status() # Raise an HTTPError for bad responses (4xx or 5xx)
        # print(f"Frame sent successfully. Server response: {response.status_code}")
    except requests.exceptions.ConnectionError as e:
        print(f"Connection Error: Could not connect to {COLAB_SERVER_URL}. Is the Colab server running? {e}")
        time.sleep(1) # Wait a bit before retrying
    except requests.exceptions.RequestException as e:
        print(f"Request Error: {e}")
    
    # Display the local stream (optional, for debugging)
    cv2.imshow('Local Webcam Stream', frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("'q' pressed. Stopping stream.")
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
print("Webcam released and windows destroyed.")