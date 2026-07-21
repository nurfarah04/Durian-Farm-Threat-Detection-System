import cv2
import requests
import time
from ultralytics import YOLO
from tenacity import retry, stop_after_attempt, wait_fixed
from picamera2 import Picamera2
import RPi.GPIO as GPIO
import telegram
import asyncio

# GPIO Pin Setup
BUZZER_PIN = 26

GPIO.setmode(GPIO.BCM)
GPIO.setup(BUZZER_PIN, GPIO.OUT)
GPIO.output(BUZZER_PIN, GPIO.LOW)

# Constants
MODEL_PATH =  'file.pt'
TELEGRAM_TOKEN = "Telegram_TOKEN" 
CHAT_ID = '5746848127'
CONFIDENCE_THRESHOLD = 0.5  # Adjust this to refine detection accuracy
FRAME_SKIP = 2  # Process every nth frame

# Initialize YOLO model
model = YOLO(MODEL_PATH)

# Initialize Telegram bot
bot = telegram.Bot(token=TELEGRAM_TOKEN)

@retry(stop=stop_after_attempt(5), wait=wait_fixed(10))
def send_photo(photo_path):
    try:
        url = f'https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto'
        with open(photo_path, 'rb') as photo_file:
            files = {'photo': photo_file}
            data = {'chat_id': CHAT_ID, 'caption': 'Monkey detected!'}
            response = requests.post(url, files=files, data=data, timeout=30)
            response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error sending photo: {e}")
        raise

async def process_frame(camera, model):
    frame = camera.capture_array()
    
    # Resize frame to reduce resolution (e.g., to 640x480)
    frame_resized = cv2.resize(frame, (640, 480))  # Adjust size as needed
    frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_RGBA2RGB) if frame_resized.shape[2] == 4 else frame_resized

    results = model(frame_rgb)
    boxes = results[0].boxes

    monkey_detected = False

    for box in boxes:
        if box.conf > CONFIDENCE_THRESHOLD:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            class_index = int(box.cls[0])
            label = model.names[class_index]
            confidence = float(box.conf)

            print(f"Detected: {label} with confidence: {confidence:.2f}")

            if label.lower() == "monkey":
                monkey_detected = True
                cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame_rgb, f"{label} ({confidence:.2f})", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    return frame_rgb, monkey_detected

async def main():
    camera = Picamera2()
    camera.start()
    time.sleep(2)

    frame_count = 0

    try:
        while True:
            frame_rgb, monkey_detected = await process_frame(camera, model)

            print(f"Monkey Detected: {monkey_detected}")

            if monkey_detected:
                GPIO.output(BUZZER_PIN, GPIO.HIGH)
                print("Buzzer ON")

                photo_path = 'detected_monkey.jpg'
                cv2.imwrite(photo_path, frame_rgb)
                await asyncio.to_thread(send_photo, photo_path)
            else:
                GPIO.output(BUZZER_PIN, GPIO.LOW)
                print("Buzzer OFF")

            cv2.imshow('Monkey Detection', frame_rgb)

            # Skip frames based on FRAME_SKIP value
            if frame_count % FRAME_SKIP == 0:
                time.sleep(0.1)  # Add a small delay to control the processing speed

            frame_count += 1

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        camera.close()
        cv2.destroyAllWindows()
        GPIO.cleanup()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        print(f"An error occurred in the main loop: {e}")
    finally:
        GPIO.cleanup()

