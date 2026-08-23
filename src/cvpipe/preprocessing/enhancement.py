import cv2

def binarize_and_clean(warped):
    height, width = warped.shape[:2]
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(
       gray, 255, 
       cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
       cv2.THRESH_BINARY, 
       blockSize=max(25, (width//40) * 2 + 1), C=10
    )
   #  kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned = cv2.medianBlur(binary, 3) #cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    return cleaned