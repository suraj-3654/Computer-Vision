import cv2
import mediapipe as mp
import pyautogui
import math
import numpy as np # Needed for reaching corners
import time

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
screen_w, screen_h = pyautogui.size()

# --- TUNING VARIABLES ---
plocX, plocY = 0, 0
smoothening = 2     # Lowered from 5 to 2.5 to reduce "lag"
neutral_zone_radius = 25  
frame_reduction = 100   # Internal margin to help reach screen corners
anchor_x, anchor_y = 0, 0

# State trackers
left_was_pinched = False
right_was_pinched = False
double_was_pinched = False
first_Click = True
double_click = False
second_click = False

while True:
    _, frame = cap.read()
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Optional: Draw the active area box so you see where the "corners" are
    cv2.rectangle(frame, (frame_reduction, frame_reduction), 
                  (w - frame_reduction, h - frame_reduction), (255, 0, 255), 2)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    output = hands.process(rgb_frame)
    hands_landmarks = output.multi_hand_landmarks

    if hands_landmarks:
        for hand in hands_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            landmarks = hand.landmark

            # Get Coordinates for Index(8), Thumb(4),  Middle(12), ring fingure(16)
            idx_x, idx_y = int(landmarks[8].x * w), int(landmarks[8].y * h)
            thm_x, thm_y = int(landmarks[4].x * w), int(landmarks[4].y * h)
            mid_x, mid_y = int(landmarks[12].x * w), int(landmarks[12].y * h)
            ring_x, ring_y = int(landmarks[16].x * w), int(landmarks[16].y * h)

            # --- CORNER REACHING LOGIC (INTERPOLATION) ---
            # Maps camera coordinates to screen coordinates with a buffer
            target_x = np.interp(idx_x, (frame_reduction, w - frame_reduction), (0, screen_w))
            target_y = np.interp(idx_y, (frame_reduction, h - frame_reduction), (0, screen_h))

            # Calculate distances for gestures
            dist_left = math.hypot(idx_x - thm_x, idx_y - thm_y)
            dist_right = math.hypot(idx_x - mid_x, idx_y - mid_y)
            dist_double_tap = math.hypot(idx_x - ring_x, idx_y - ring_y)

            # --- 1. HANDLE LEFT CLICK & NEUTRAL ZONE ---
            if dist_left < 30:
                if  first_Click:
                    first_click_time = time.time()
                    print("First click occured...")
                if  second_click:
                    first_Click = True
                    print("second click occured...")
                    current_click_time = time.time()
                    time_diff = current_click_time - first_click_time
                    print(f"{time_diff:.2f}")
                    # print(time_diff)
                    if time_diff < 0.3:
                        pyautogui.doubleClick()
                        print("Double click occured.")
                        first_Click = True
                        break

                elif not left_was_pinched:
                    pyautogui.click()
                    cv2.circle(frame, (idx_x, idx_y), 15, (0, 255, 0), cv2.FILLED)
                    anchor_x, anchor_y = idx_x, idx_y 
                    left_was_pinched = True
                    second_click = True
                    print("left clicked...")

                # Neutral Zone Logic
                move_dist = math.hypot(idx_x - anchor_x, idx_y - anchor_y)
                if move_dist > neutral_zone_radius:
                    curr_x = plocX + (target_x - plocX) / smoothening
                    curr_y = plocY + (target_y - plocY) / smoothening
                    pyautogui.moveTo(curr_x, curr_y)
                    plocX, plocY = curr_x, curr_y

            # --- 2. HANDLE RIGHT CLICK ---
            elif dist_right < 30:
                if not right_was_pinched:
                    pyautogui.rightClick()
                    cv2.circle(frame, (mid_x, mid_y), 15, (0, 0, 255), cv2.FILLED)
                    right_was_pinched = True
                    print("right clicked...")

            # --- 3. NORMAL MOVEMENT (NO BUTTONS PRESSED) ---
            else:
                left_was_pinched = False
                right_was_pinched = False

                # Responsive Smoothing
                curr_x = plocX + (target_x - plocX) / smoothening
                curr_y = plocY + (target_y - plocY) / smoothening

                pyautogui.moveTo(curr_x, curr_y)
                plocX, plocY = curr_x, curr_y

    cv2.imshow('Virtual Mouse Pro Optimized', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()