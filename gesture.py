import cv2
import mediapipe as mp
import numpy as np

class HandGestureRecognizer:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils

    def recognize_gesture(self, hand_landmarks):
        """
        Recognize basic gestures based on finger positions
        Returns the name of the gesture
        """
        points = []
        for landmark in hand_landmarks.landmark:
            points.append((landmark.x, landmark.y, landmark.z))
        
        fingers_up = self._count_fingers_up(points)
        
        # Calculate additional hand metrics
        palm_size = self._calculate_palm_size(points)
        finger_angles = self._calculate_finger_angles(points)
        
        # Enhanced gesture recognition
        if sum(fingers_up) == 0:
            return "Fist"
        elif sum(fingers_up) == 5 and palm_size > 0.3:
            return "Open Hand"
        elif fingers_up == [0, 1, 1, 0, 0] and finger_angles[1] < 0.3:
            return "Peace Sign"
        elif fingers_up == [1, 0, 0, 0, 0] and points[4][1] < points[3][1]:
            return "Thumbs Up"
        elif fingers_up == [0, 1, 0, 0, 0]:
            return "Point"
        elif fingers_up == [1, 1, 1, 1, 1] and palm_size < 0.2:
            return "Small Hand"
        elif fingers_up == [0, 1, 1, 1, 0]:
            return "Three Fingers"
        else:
            return "Unknown Gesture"

    def _count_fingers_up(self, points):
        """
        Count which fingers are up
        Returns a list of 5 booleans (thumb, index, middle, ring, pinky)
        """
        fingers_up = []
        

        if points[4][0] > points[3][0]:  
            fingers_up.append(1)
        else:
            fingers_up.append(0)
        

        for tip_idx, pip_idx in [(8,6), (12,10), (16,14), (20,18)]:
            if points[tip_idx][1] < points[pip_idx][1]:
                fingers_up.append(1)
            else:
                fingers_up.append(0)
                
        return fingers_up

    def _calculate_palm_size(self, points):
        """
        Calculate the relative size of the palm
        Returns a normalized value representing palm size
        """
        # Calculate distance between wrist and middle finger MCP joint
        wrist = points[0]
        middle_mcp = points[9]
        distance = np.sqrt((wrist[0] - middle_mcp[0])**2 + 
                         (wrist[1] - middle_mcp[1])**2)
        
        # Calculate palm size
        palm_size = distance / np.sqrt(points[0][0]**2 + points[0][1]**2)
        
        return palm_size

    def _calculate_finger_angles(self, points):
        """
        Calculate the angles between fingers
        Returns a list of 5 angles (thumb, index, middle, ring, pinky)
        """
        angles = []
        
        # Calculate angle between thumb and index finger
        thumb = points[4]
        index = points[6]
        angle = np.arctan2(index[1] - thumb[1], index[0] - thumb[0])
        angles.append(angle)
        
        # Calculate angle between index and middle fingers
        index = points[6]
        middle = points[8]
        angle = np.arctan2(middle[1] - index[1], middle[0] - index[0])
        angles.append(angle)
        
        # Calculate angle between middle and ring fingers
        middle = points[8]
        ring = points[10]
        angle = np.arctan2(ring[1] - middle[1], ring[0] - middle[0])
        angles.append(angle)
        
        # Calculate angle between ring and pinky fingers
        ring = points[10]
        pinky = points[12]
        angle = np.arctan2(pinky[1] - ring[1], pinky[0] - ring[0])
        angles.append(angle)
        
        # Calculate angle between pinky and thumb fingers
        pinky = points[12]
        thumb = points[4]
        angle = np.arctan2(thumb[1] - pinky[1], thumb[0] - pinky[0])
        angles.append(angle)
        
        return angles

    def process_frame(self, frame):

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        

        results = self.hands.process(rgb_frame)
        

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:

                self.mp_draw.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    self.mp_hands.HAND_CONNECTIONS
                )
                

                gesture = self.recognize_gesture(hand_landmarks)
                cv2.putText(
                    frame,
                    gesture,
                    (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )
        
        return frame

def main():
    print("Starting Hand Gesture Recognition...")
    # Initialize the webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    print("Webcam initialized successfully")
    
    recognizer = HandGestureRecognizer()
    print("Recognizer initialized. Show your hand to the camera!")
    
    while True:
        # Read frame from webcam
        ret, frame = cap.read()
        if not ret:
            break

        # Process the frame
        frame = recognizer.process_frame(frame)

        # Display the frame
        cv2.imshow('Hand Gesture Recognition', frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
