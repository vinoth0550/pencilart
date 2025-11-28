import cv2
import numpy as np

img = cv2.imread("rose.jpg")

# Convert to gray
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Increase contrast
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
gray = clahe.apply(gray)

# Invert and blur
inverted = 255 - gray
blur = cv2.GaussianBlur(inverted, (25, 25), 0)

# Pencil sketch (darkened)
pencil = cv2.divide(gray, 255 - blur, scale=128)

# Sharpen
kernel = np.array([[0, -1, 0],
                   [-1, 5, -1],
                   [0, -1, 0]])
pencil = cv2.filter2D(pencil, -1, kernel)

cv2.imwrite("dark_pencil.jpg", pencil)