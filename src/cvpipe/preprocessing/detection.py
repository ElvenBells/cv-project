import numpy as np
import cv2


def find_document_contour(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    blurred = cv2.GaussianBlur(clahe.apply(gray), (11, 11), 0)
    median = np.median(blurred)
    lower = max(0, 0.7 * median)
    upper = min(255, 1.3 * median)
    canny = cv2.Canny(blurred, lower, upper)
    dilated = cv2.dilate(canny, None, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    for i, cont in enumerate(sorted_contours):
        peri = cv2.arcLength(cont, True)
        epsilon = 0.02 * peri
        approx = cv2.approxPolyDP(cont, epsilon, True)
        if len(approx) == 4:
                return approx
    
    best_contour = sorted_contours[0]
    rect = cv2.minAreaRect(best_contour)
    box = cv2.boxPoints(rect)
    
    return np.array(box, dtype="float32")