import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_pose = mp.solutions.pose

FEATURE_SIZE = 158


class HandLandmarkExtractor:
    def __init__(
        self,
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    ):
        self.hands = mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self.face = mp_face.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.7,
            min_tracking_confidence=min_tracking_confidence,
        )

        self.pose = mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.7,
            min_tracking_confidence=min_tracking_confidence,
        )

    def _normalize(self, landmarks):
        wrist = landmarks[0]
        centered = landmarks - wrist
        scale = np.linalg.norm(centered[9]) + 1e-6
        normalized = centered / scale
        global_center = landmarks.mean(axis=0)
        return normalized, global_center

    def extract(self, image_bgr):
        image_bgr = cv2.resize(image_bgr, (640, 480))
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        hand_results = self.hands.process(image_rgb)
        face_results = self.face.process(image_rgb)
        pose_results = self.pose.process(image_rgb)

        left_hand = np.zeros((21, 3), dtype=np.float32)
        right_hand = np.zeros((21, 3), dtype=np.float32)
        left_global = np.zeros(3, dtype=np.float32)
        right_global = np.zeros(3, dtype=np.float32)
        left_distances = np.zeros(5, dtype=np.float32)
        right_distances = np.zeros(5, dtype=np.float32)
        left_ear = np.zeros(2, dtype=np.float32)
        right_ear = np.zeros(2, dtype=np.float32)

        # Face processing
        face_points = None
        face_scale = 1.0
        if face_results.multi_face_landmarks:
            face_landmarks = face_results.multi_face_landmarks[0]
            idxs = {
                "nose": 1,
                "chin": 152,
                "forehead": 10,
                "left_cheek": 234,
                "right_cheek": 454,
                "left_ear": 127,
                "right_ear": 356,
            }
            face_points = {}
            for k, i in idxs.items():
                lm = face_landmarks.landmark[i]
                face_points[k] = np.array([lm.x, lm.y, lm.z], dtype=np.float32)
            face_scale = np.linalg.norm(
                face_points["chin"] - face_points["forehead"]
            ) + 1e-6

        if hand_results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(
                hand_results.multi_hand_landmarks,
                hand_results.multi_handedness,
            ):
                landmarks = np.array(
                    [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
                    dtype=np.float32,
                )

                normalized, global_center = self._normalize(landmarks)
                thumb_tip = landmarks[4]
                label = handedness.classification[0].label

                face_dist = np.zeros(5, dtype=np.float32)
                ear_dist = np.zeros(2, dtype=np.float32)

                if face_points is not None:
                    keys_face = ["nose", "chin", "forehead", "left_cheek", "right_cheek"]
                    for i, key in enumerate(keys_face):
                        dist = np.linalg.norm(thumb_tip - face_points[key])
                        face_dist[i] = dist / face_scale

                    keys_ear = ["left_ear", "right_ear"]
                    for i, key in enumerate(keys_ear):
                        dist = np.linalg.norm(thumb_tip - face_points[key])
                        ear_dist[i] = dist / face_scale

                if label == "Left":
                    left_hand = normalized
                    left_global = global_center
                    left_distances = face_dist
                    left_ear = ear_dist
                else:
                    right_hand = normalized
                    right_global = global_center
                    right_distances = face_dist
                    right_ear = ear_dist

        pose_upper = np.zeros((4, 3), dtype=np.float32)
        if pose_results.pose_landmarks:
            landmarks = np.array(
                [[lm.x, lm.y, lm.z] for lm in pose_results.pose_landmarks.landmark],
                dtype=np.float32,
            )
            selected = landmarks[[11, 12, 13, 14]]
            left_shoulder = landmarks[11]
            right_shoulder = landmarks[12]
            center = (left_shoulder + right_shoulder) / 2
            scale = np.linalg.norm(left_shoulder - right_shoulder) + 1e-6
            pose_upper = (selected - center) / scale

        features = np.concatenate(
            [
                left_hand.flatten(),
                right_hand.flatten(),
                left_global,
                right_global,
                left_distances,
                right_distances,
                left_ear,
                right_ear,
                pose_upper.flatten(),
            ]
        )

        if features.shape[0] != FEATURE_SIZE:
            return np.zeros(FEATURE_SIZE, dtype=np.float32)

        return features.astype(np.float32)