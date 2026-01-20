import cv2
import mediapipe as mp
import urllib.request
import os
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from gtts import gTTS
from io import BytesIO
import pygame
import threading

# Mapping
gestures = {
    "ONE": "Halo!",
    "TWO": "Perkenalkan, nama saya bagus",
    "FIVE": "Terimakasih",
    "FIST": "salam kenal"
}

# Cache TTS
audio_cache = {}

# Auto-download model
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = "hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print("Downloading model... (~40-50MB)")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Selesai!")

# Setup MediaPipe
BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,  # Cukup 1 tangan biar lebih cepat
    min_hand_detection_confidence=0.6,  # Naikin sedikit biar kurang false positive
    min_tracking_confidence=0.6
)

landmarker = HandLandmarker.create_from_options(options)

# Pygame init dengan buffer kecil (kurangi latency audio)
pygame.mixer.pre_init(44100, -16, 2, 512)
pygame.mixer.init()
pygame.mixer.music.set_volume(0.9)

# Fungsi play audio di thread terpisah
def play_audio_thread(text):
    try:
        if text not in audio_cache:
            print(f"Generate TTS: '{text}' (sekali saja)")
            tts = gTTS(text=text, lang='id', slow=False)
            fp = BytesIO()
            tts.write_to_fp(fp)
            fp.seek(0)
            audio_cache[text] = fp
        else:
            audio_cache[text].seek(0)

        pygame.mixer.music.load(audio_cache[text], "mp3")
        pygame.mixer.music.play()

        clock = pygame.time.Clock()
        while pygame.mixer.music.get_busy():
            clock.tick(30)
    except Exception as e:
        print(f"Error audio: {e}")

# Fungsi speak (non-blocking)
def speak(text):
    threading.Thread(target=play_audio_thread, args=(text,), daemon=True).start()

# Hitung jari
def count_fingers_up(hand_landmarks_list):
    if not hand_landmarks_list:
        return 0
    landmarks = hand_landmarks_list[0]
    fingers = 0
    if landmarks[4].x < landmarks[2].x:
        fingers += 1
    if landmarks[8].y < landmarks[6].y: fingers += 1
    if landmarks[12].y < landmarks[10].y: fingers += 1
    if landmarks[16].y < landmarks[14].y: fingers += 1
    if landmarks[20].y < landmarks[18].y: fingers += 1
    return fingers

def get_gesture(fingers_count):
    if fingers_count == 0: return "FIST"
    if fingers_count == 1: return "ONE"
    if fingers_count == 2: return "TWO"
    if fingers_count == 5: return "FIVE"
    return None

# Webcam (coba resolusi lebih rendah kalau masih lemot)
cap = cv2.VideoCapture(0)
# cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # Uncomment kalau lemot parah
# cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

prev_gesture = None

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    image = cv2.flip(image, 1)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

    timestamp_ms = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)

    detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

    annotated_image = image.copy()
    gesture_text = "Tunjukkan tangan..."

    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            for landmark in hand_landmarks:
                x = int(landmark.x * image.shape[1])
                y = int(landmark.y * image.shape[0])
                cv2.circle(annotated_image, (x, y), 4, (0, 255, 0), -1)

        fingers = count_fingers_up(detection_result.hand_landmarks)
        gesture = get_gesture(fingers)

        if gesture in gestures:
            gesture_text = gestures[gesture]

            if gesture != prev_gesture:
                speak(gesture_text)
                prev_gesture = gesture

        cv2.putText(annotated_image, f"Jari: {fingers}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(annotated_image, gesture_text, (50, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 180, 255), 3, cv2.LINE_AA)

    cv2.imshow('Gesture + Suara (Smooth)', annotated_image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()