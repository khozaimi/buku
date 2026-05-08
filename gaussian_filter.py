import cv2
import matplotlib.pyplot as plt

# === 1. Baca citra ===
img = cv2.imread('pap_smear.jpg')

# Validasi gambar
if img is None:
    raise ValueError("Gambar tidak ditemukan. Periksa path file.")

# Konversi ke RGB untuk visualisasi
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# === 2. Terapkan Gaussian Filter ===
# kernel size (harus ganjil), sigma = 1.0
gaussian_filtered = cv2.GaussianBlur(img_rgb, (5, 5), sigmaX=1.0)

# === 3. Tampilkan hasil ===
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.title('Citra Asli')
plt.imshow(img_rgb)
plt.axis('off')

plt.subplot(1,2,2)
plt.title('Gaussian Filter (5x5, σ=1.0)')
plt.imshow(gaussian_filtered)
plt.axis('off')

plt.tight_layout()
plt.show()
