import time
import cv2
import mediapipe as mp
import numpy as np

from gesture_engine import GestureEngine


FRIENDLY_NAMES = {
    "pinch": "Pinch (Select)",
    "thumbs-up": "Thumbs Up",
    "palm": "Open Palm",
    "fist": "Fist",
    "swipe-left": "Point / Swipe Left",
    "swipe-right": "Point / Swipe Right",
    "peace": "Peace Sign",
    "neutral": "Neutral / Idle",
    "none": "No Hand Detected",
}


class HandGestureRecognizer:
    """Standalone OpenCV wrapper powered by the biomechanical GestureEngine."""

    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.65,
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.engine = GestureEngine()

    def recognize_gesture(self, hand_landmarks, aspect_ratio: float = 4.0 / 3.0) -> str:
        landmarks = [
            {"x": lm.x, "y": lm.y, "z": lm.z} for lm in hand_landmarks.landmark
        ]
        result = self.engine.classify_landmarks(landmarks, aspect_ratio=aspect_ratio)
        return FRIENDLY_NAMES.get(result["gesture"], result["gesture_label"])

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        ar = float(w) / float(max(h, 1))

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            self.mp_draw.draw_landmarks(
                frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
            )
            landmarks = [
                {"x": lm.x, "y": lm.y, "z": lm.z} for lm in hand_landmarks.landmark
            ]
            telemetry = self.engine.classify_landmarks(landmarks, aspect_ratio=ar)
            gesture_name = FRIENDLY_NAMES.get(telemetry["gesture"], telemetry["gesture_label"])
            conf_pct = int(round(telemetry["confidence"] * 100))

            cv2.putText(
                frame,
                f"Gesture: {gesture_name} ({conf_pct}%)",
                (20, 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 240, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            self.engine.reset_state()

        return frame


def main():
    print("Starting Biomechanical Hand Gesture Recognition...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    recognizer = HandGestureRecognizer()
    prev_time = 0.0

    print("Webcam active. Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        processed_frame = recognizer.process_frame(frame)

        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0.0
        prev_time = curr_time

        cv2.putText(
            processed_frame,
            f"FPS: {int(fps)}",
            (20, 84),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 163),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("VisionAI Biomechanical Gesture Recognition", processed_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
