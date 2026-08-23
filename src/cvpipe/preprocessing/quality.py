import cv2

def calculate_blur_score(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplas = cv2.Laplacian(gray, cv2.CV_64F)
    
    return laplas.var()