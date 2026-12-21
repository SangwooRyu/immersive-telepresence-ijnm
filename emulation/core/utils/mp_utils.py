import cv2
import numpy as np
import mediapipe as mp
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2

class FaceMask():
    def __init__(self):
        lines = mp.solutions.face_mesh.FACEMESH_TESSELATION

        landmark_len = 478

        vertex_nearby = []
        for i in range(landmark_len):
            nearbys = []
            for l in lines:
                if i in l:
                    target = l[0]
                    if l[0] == i:
                        target = l[1]
                    if target not in nearbys:
                        nearbys.append(target)
            vertex_nearby.append(nearbys)

        self.triangles = []
        for l in lines:
            for i, v in enumerate(vertex_nearby):
                if l[0] in v and l[1] in v:
                    triangle = [l[0], l[1], i]
                    self.triangles.append(triangle)

        reye = [(33, 7), (7, 163), (163, 144), (144, 145), (145, 153), (153, 154), (154, 155), (155, 133),
        (173, 133), (157, 173), (158, 157), (159, 158), (160, 159), (161, 160), (246, 161), (33, 246)]
        leye = [(263, 249), (249, 390), (390, 373), (373, 374), (374, 380), (380, 381), (381, 382), (382, 362),
                (398, 362), (384, 398), (385, 384), (386, 385), (387, 386), (388, 387), (466, 388), (263, 466)]

        self.reye_points = []
        for l in reye:
            if l[0] not in self.reye_points:
                self.reye_points.append(l[0])
            if l[1] not in self.reye_points:
                self.reye_points.append(l[1])

        self.leye_points = []
        for l in leye:
            if l[0] not in self.leye_points:
                self.leye_points.append(l[0])
            if l[1] not in self.leye_points:
                self.leye_points.append(l[1])

    def draw_mask(self, img, landmark_res):
        h, w, _ = img.numpy_view().shape
        mask_img = np.zeros((h, w))
        
        for t in self.triangles:
            p1 = [int(landmark_res[t[0]].x * w), int(landmark_res[t[0]].y * h)]
            p2 = [int(landmark_res[t[1]].x * w), int(landmark_res[t[1]].y * h)]
            p3 = [int(landmark_res[t[2]].x * w), int(landmark_res[t[2]].y * h)]
            triangle_cnt = np.array([p1, p2, p3])
            cv2.drawContours(mask_img, [triangle_cnt], 0, 255, -1)

        reye_countour = []
        for p in self.reye_points:
            p1 = [int(landmark_res[p].x * w), int(landmark_res[p].y * h)]
            reye_countour.append(p1)
        triangle_cnt = np.array(reye_countour)
        cv2.drawContours(mask_img, [triangle_cnt], 0, 255, -1)

        leye_countour = []
        for p in self.leye_points:
            p1 = [int(landmark_res[p].x * w), int(landmark_res[p].y * h)]
            leye_countour.append(p1)
        triangle_cnt = np.array(leye_countour)
        cv2.drawContours(mask_img, [triangle_cnt], 0, 255, -1)

        return mask_img


def draw_landmarks_on_image(rgb_image, detection_result):
    face_landmarks_list = detection_result.face_landmarks
    annotated_image = np.copy(rgb_image)

    # Loop through the detected faces to visualize.
    for idx in range(len(face_landmarks_list)):
        face_landmarks = face_landmarks_list[idx]

        # Draw the face landmarks.
        face_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        face_landmarks_proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in face_landmarks
        ])

        solutions.drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks_proto,
            connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles
            .get_default_face_mesh_tesselation_style())
        solutions.drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks_proto,
            connections=mp.solutions.face_mesh.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles
            .get_default_face_mesh_contours_style())
        solutions.drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks_proto,
            connections=mp.solutions.face_mesh.FACEMESH_IRISES,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp.solutions.drawing_styles
                .get_default_face_mesh_iris_connections_style())

    return annotated_image

