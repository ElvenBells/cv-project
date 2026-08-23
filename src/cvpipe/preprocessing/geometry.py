import numpy as np
import cv2
import math

def order_points(pts):
    pts = np.array(pts, dtype="float32")
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[2] =  pts[np.argmax(s)]
    rect[3] = pts[np.argmax(diff)] 
    
    return rect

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