import cv2
import numpy as np
import mediapipe as mp
from collections import deque

# Store points for different colors
bpoints = [deque(maxlen=1024)]
gpoints = [deque(maxlen=1024)]
rpoints = [deque(maxlen=1024)]
ypoints = [deque(maxlen=1024)]

blue_index = 0
green_index = 0
red_index = 0
yellow_index = 0

colors = [(255,0,0), (0,255,0), (0,0,255), (0,255,255)]
colorIndex = 0

# White canvas
paintWindow = np.ones((471,636,3), dtype=np.uint8) * 255

# Draw buttons
paintWindow = cv2.rectangle(paintWindow, (40,1), (140,65), (0,0,0), 2)
paintWindow = cv2.rectangle(paintWindow, (160,1), (255,65), (255,0,0), 2)
paintWindow = cv2.rectangle(paintWindow, (275,1), (370,65), (0,255,0), 2)
paintWindow = cv2.rectangle(paintWindow, (390,1), (485,65), (0,0,255), 2)
paintWindow = cv2.rectangle(paintWindow, (505,1), (600,65), (0,255,255), 2)

cv2.putText(paintWindow, "CLEAR", (49,33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
cv2.putText(paintWindow, "BLUE", (185,33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
cv2.putText(paintWindow, "GREEN", (298,33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
cv2.putText(paintWindow, "RED", (420,33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
cv2.putText(paintWindow, "YELLOW", (520,33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)

cv2.namedWindow('Paint', cv2.WINDOW_AUTOSIZE)

# Mediapipe setup
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mpDraw = mp.solutions.drawing_utils

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    framergb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Draw buttons on live frame
    frame = cv2.rectangle(frame, (40,1), (140,65), (0,0,0), 2)
    frame = cv2.rectangle(frame, (160,1), (255,65), (255,0,0), 2)
    frame = cv2.rectangle(frame, (275,1), (370,65), (0,255,0), 2)
    frame = cv2.rectangle(frame, (390,1), (485,65), (0,0,255), 2)
    frame = cv2.rectangle(frame, (505,1), (600,65), (0,255,255), 2)

    cv2.putText(frame, "CLEAR", (49,33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
    cv2.putText(frame, "BLUE", (185,33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
    cv2.putText(frame, "GREEN", (298,33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
    cv2.putText(frame, "RED", (420,33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
    cv2.putText(frame, "YELLOW", (520,33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)

    result = hands.process(framergb)

    if result.multi_hand_landmarks:
        for handslms in result.multi_hand_landmarks:

            lm_list = []
            for id, lm in enumerate(handslms.landmark):
                h, w, _ = frame.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((cx, cy))

            index_finger = lm_list[8]
            thumb_tip = lm_list[4]

            # Calculate distance between thumb and index
            distance = np.sqrt((thumb_tip[0] - index_finger[0])**2 +
                               (thumb_tip[1] - index_finger[1])**2)

            # If fingers touching → Pause drawing
            if distance < 30:
                pass  # Do nothing (Pause mode)

            else:
                # Button selection area
                if index_finger[1] <= 65:

                    if 40 <= index_finger[0] <= 140:
                        bpoints = [deque(maxlen=1024)]
                        gpoints = [deque(maxlen=1024)]
                        rpoints = [deque(maxlen=1024)]
                        ypoints = [deque(maxlen=1024)]
                        blue_index = green_index = red_index = yellow_index = 0
                        paintWindow[67:,:,:] = 255

                    elif 160 <= index_finger[0] <= 255:
                        colorIndex = 0
                    elif 275 <= index_finger[0] <= 370:
                        colorIndex = 1
                    elif 390 <= index_finger[0] <= 485:
                        colorIndex = 2
                    elif 505 <= index_finger[0] <= 600:
                        colorIndex = 3

                else:
                    if colorIndex == 0:
                        bpoints[blue_index].appendleft(index_finger)
                    elif colorIndex == 1:
                        gpoints[green_index].appendleft(index_finger)
                    elif colorIndex == 2:
                        rpoints[red_index].appendleft(index_finger)
                    elif colorIndex == 3:
                        ypoints[yellow_index].appendleft(index_finger)

            mpDraw.draw_landmarks(frame, handslms, mpHands.HAND_CONNECTIONS)

    # Draw lines
    points = [bpoints, gpoints, rpoints, ypoints]

    for i in range(len(points)):
        for j in range(len(points[i])):
            for k in range(1, len(points[i][j])):
                if points[i][j][k-1] is None or points[i][j][k] is None:
                    continue
                cv2.line(frame, points[i][j][k-1], points[i][j][k], colors[i], 5)
                cv2.line(paintWindow, points[i][j][k-1], points[i][j][k], colors[i], 5)

    cv2.imshow("Output", frame)
    cv2.imshow("Paint", paintWindow)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()