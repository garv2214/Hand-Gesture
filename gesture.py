import time
import cv2
import mediapipe as mp
import numpy as np


class HandGestureRecognizer:

  def __init__(self):
    self.mp_hands = mp.solutions.hands
    # model_complexity=0 makes inference significantly faster
    self.hands = self.mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=0,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    )
    self.mp_draw = mp.solutions.drawing_utils

  def recognize_gesture(self, hand_landmarks) -> str:
    """Recognize basic gestures based on vectorized landmark positions."""
    # Convert landmarks to a single NumPy array once for fast vector math
    points = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark], dtype=np.float32
    )

    fingers_up = self._count_fingers_up(points)
    palm_size = self._calculate_palm_size(points)
    finger_angles = self._calculate_finger_angles(points)

    # Gesture Classification Logic
    finger_sum = sum(fingers_up)
    if finger_sum == 0:
      return "Fist"
    elif finger_sum == 5 and palm_size > 0.3:
      return "Open Hand"
    elif fingers_up == [0, 1, 1, 0, 0] and finger_angles[1] < 0.3:
      return "Peace Sign"
    elif fingers_up == [1, 0, 0, 0, 0] and points[4][1] < points[3][1]:
      return "Thumbs Up"
    elif fingers_up == [0, 1, 0, 0, 0]:
      return "Point"
    elif finger_sum == 5 and palm_size < 0.2:
      return "Small Hand"
    elif fingers_up == [0, 1, 1, 1, 0]:
      return "Three Fingers"
    else:
      return "Unknown Gesture"

  def _count_fingers_up(self, points: np.ndarray) -> list:
    """Vectorized calculation to check which fingers are raised."""
    fingers_up = []

    # Thumb check (X-axis comparison)
    fingers_up.append(1 if points[4][0] > points[3][0] else 0)

    # Four fingers check (Y-axis comparison: Tip vs PIP joint)
    for tip_idx, pip_idx in [(8, 6), (12, 10), (16, 14), (20, 18)]:
      fingers_up.append(1 if points[tip_idx][1] < points[pip_idx][1] else 0)

    return fingers_up

  def _calculate_palm_size(self, points: np.ndarray) -> float:
    """Calculate relative palm size using fast NumPy norms."""
    wrist = points[0, :2]
    middle_mcp = points[9, :2]
    distance = np.linalg.norm(wrist - middle_mcp)
    origin_dist = np.linalg.norm(wrist)

    return float(distance / origin_dist) if origin_dist > 0 else 0.0

  def _calculate_finger_angles(self, points: np.ndarray) -> list:
    """Calculate relative angles between adjacent fingers using arctan2."""
    pairs = [(4, 6), (6, 8), (8, 10), (10, 12), (12, 4)]
    angles = []

    for p1_idx, p2_idx in pairs:
      p1, p2 = points[p1_idx], points[p2_idx]
      angle = np.arctan2(p2[1] - p1[1], p2[0] - p1[0])
      angles.append(float(angle))

    return angles

  def process_frame(self, frame: np.ndarray) -> np.ndarray:
    # Optional: Resize frame for rapid processing if input is too high-res
    # frame = cv2.resize(frame, (640, 480))

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = self.hands.process(rgb_frame)

    if results.multi_hand_landmarks:
      for hand_landmarks in results.multi_hand_landmarks:
        self.mp_draw.draw_landmarks(
            frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
        )

        gesture = self.recognize_gesture(hand_landmarks)
        cv2.putText(
            frame,
            f"Gesture: {gesture}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    return frame


def main():
  print("Starting Optimized Hand Gesture Recognition...")
  cap = cv2.VideoCapture(0)

  if not cap.isOpened():
    print("Error: Could not open webcam")
    return

  recognizer = HandGestureRecognizer()
  prev_time = 0

  print("Webcam active. Press 'q' to exit.")

  while True:
    ret, frame = cap.read()
    if not ret:
      break

    # Process frame through optimization pipeline
    processed_frame = recognizer.process_frame(frame)

    # Calculate and display FPS counter
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
    prev_time = curr_time

    cv2.putText(
        processed_frame,
        f"FPS: {int(fps)}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.imshow("Optimized Hand Gesture Recognition", processed_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
      break

  cap.release()
  cv2.destroyAllWindows()


if __name__ == "__main__":
  main()