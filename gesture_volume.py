import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# ---------------------------
# MediaPipe Setup (Hands Only)
# ---------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
mp_draw = mp.solutions.drawing_utils

# ---------------------------
# Volume Setup
# ---------------------------
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(
    IAudioEndpointVolume._iid_, CLSCTX_ALL, None
)
volume = cast(interface, POINTER(IAudioEndpointVolume))
volume.SetMute(0, None)

# ---------------------------
# Camera Setup (16:9 small)
# ---------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

# ---------------------------
# Floating Mini Window Setup
# ---------------------------
screen_width, screen_height = pyautogui.size()

window_width = 400
window_height = 225
window_name = "Gesture Mini Control"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, window_width, window_height)
cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)

# Move window to top-right corner safely
cv2.moveWindow(
    window_name,
    screen_width - window_width - 20,
    40
)

# ---------------------------
# Stability Variables
# ---------------------------
prev_vol = 0
smooth_factor = 0.15
min_length = 40
max_length = 200

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            thumb = hand_landmarks.landmark[4]
            index = hand_landmarks.landmark[8]

            h, w, _ = img.shape
            thumb_x, thumb_y = int(thumb.x * w), int(thumb.y * h)
            index_x, index_y = int(index.x * w), int(index.y * h)

            length = np.hypot(index_x - thumb_x, index_y - thumb_y)
            length = np.clip(length, min_length, max_length)

            vol_percent = np.interp(length, [min_length, max_length], [0, 100])
            vol_percent = int(vol_percent / 5) * 5

            target_scalar = vol_percent / 100.0
            vol = prev_vol + smooth_factor * (target_scalar - prev_vol)
            prev_vol = vol

            volume.SetMasterVolumeLevelScalar(vol, None)

            # Mini Volume Bar
            vol_bar = np.interp(vol_percent, [0, 100], [180, 60])
            cv2.rectangle(img, (20, 60), (40, 180), (0, 255, 0), 2)
            cv2.rectangle(img, (20, int(vol_bar)), (40, 180), (0, 255, 0), cv2.FILLED)

            cv2.putText(img, f'{vol_percent}%',
                        (10, 210),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1)

    cv2.putText(img, "Gesture Volume",
                (120, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                1)

    cv2.imshow(window_name, img)

    # Proper close handlingqq
    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
        break


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()