import cv2
import numpy as np
import math
from cvpipe.preprocessing.quality import calculate_blur_score
from cvpipe.preprocessing.geometry import order_points
from cvpipe.preprocessing.geometry import four_point_transform
from cvpipe.preprocessing.detection import find_document_contour
from cvpipe.preprocessing.enhancement import binarize_and_clean

class DocumentPreprocessingPipeline:
    def __init__(self, blur_threshold=100.0):
        self.blur_threshold = blur_threshold

    def process(self, image_path):
        # 1. Загрузка изображения
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Не удалось загрузить изображение: {image_path}")

        # 2. Оценка размытия
        blur_score = calculate_blur_score(image)
        is_blurry = blur_score < self.blur_threshold

        # 3. Поиск контура документа
        contour = find_document_contour(image)
        if contour is None:
            return {
                "success": False, 
                "reason": "Контур документа не найден", 
                "blur_score": blur_score
            }

        # 4. Упорядочивание точек контура для трансформации
        # Ожидается, что find_document_contour возвращает 4 точки вида [[x1,y1], [x2,y2]...]
        ordered_pts = order_points(contour.reshape(4, 2))

        # 5. Перспективное преобразование (Warp Perspective)
        # Вычисляем ширину и высоту нового изображения с помощью math.dist
        warped = four_point_transform(image, ordered_pts)

        # 6. Бинаризация и очистка финального изображения
        final_image = binarize_and_clean(warped)

        return {
            "success": True,
            "blur_score": blur_score,
            "is_blurry": is_blurry,
            "original": image,
            "warped": warped,
            "final": final_image
        }