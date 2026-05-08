import cv2
import numpy as np

# Membaca citra
image = cv2.imread("image.jpg")

# Konversi BGR ke LAB
lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

# Memisahkan channel
l, a, b = cv2.split(lab)

# CLAHE pada channel L
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
cl = clahe.apply(l)

# Menggabungkan kembali channel
limg = cv2.merge((cl,a,b))

# Konversi kembali ke BGR
final = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

# Simpan hasil
cv2.imwrite("clahe_result.jpg", final)

# Tampilkan hasil
cv2.imshow("Original", image)
cv2.imshow("CLAHE", final)
cv2.waitKey(0)
cv2.destroyAllWindows()