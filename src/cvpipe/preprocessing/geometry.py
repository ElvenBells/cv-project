import numpy as np
import cv2
import math

def order_points(pts):
    pts = np.array(pts, dtype="float32")
    rect = np.zeros((4, 2), dtype="float32")

    center = (sum(x for x, y in pts) / len(pts),
             sum(y for x, y in pts) / len(pts))
    shifted = pts - center
    angles = np.atan2(shifted[:,1], shifted[:, 0])
    sort_ind = np.argsort(angles)
    sorted_pts = shifted[sort_ind] + center
    
    return sorted_pts

def four_point_transform(image, pts):
    src_pts = np.array(pts, dtype="float32")
    widthA = math.dist(src_pts[2], src_pts[3])
    widthB = math.dist(src_pts[1], src_pts[0])
    maxWidth = int(max(widthA, widthB))
    heightA = math.dist(src_pts[0], src_pts[3])
    heightB = math.dist(src_pts[1], src_pts[2])
    maxHeight = int(max(heightA, heightB))
    dst = np.array([
       [0, 0],                        # TL
       [maxWidth - 1, 0],             # TR
       [maxWidth - 1, maxHeight - 1], # BR
       [0, maxHeight - 1]             # BL
    ], dtype="float32")
    M = cv2.getPerspectiveTransform(src_pts, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    
    return warped