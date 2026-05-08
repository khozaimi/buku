import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import wiener

# === 1. Baca citra ===
img = cv2.imread('pap_smear.jpg')

# Validasi gambar
if img is None:
    raise ValueError("Gambar tidak ditemukan. Periksa path file.")

# Konversi ke RGB (karena OpenCV membaca dalam format BGR)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# === 2. Konversi ke grayscale (opsional, umum untuk denoising) ===
img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

# === 3. Terapkan Wiener Filter ===
# ukuran window (kernel), misalnya 5x5
filtered = wiener(img_gray, (5, 5))

# Konversi ke uint8 agar bisa ditampilkan dengan baik
filtered = np.uint8(filtered)

# === 4. Tampilkan hasil ===
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.title('Citra Asli (Grayscale)')
plt.imshow(img_gray, cmap='gray')
plt.axis('off')

plt.subplot(1,2,2)
plt.title('Hasil Wiener Filter')
plt.imshow(filtered, cmap='gray')
plt.axis('off')

plt.tight_layout()
plt.show()
