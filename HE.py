import cv2
import matplotlib.pyplot as plt

# === 1. Baca gambar RGB ===
img = cv2.imread('image3.png')
if img is None:
    raise FileNotFoundError("File 'image1.bmp' tidak ditemukan!")

# Ubah dari BGR (OpenCV default) ke RGB
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# === 2. Pisahkan channel RGB ===
r, g, b = cv2.split(img_rgb)

# === 3. Equalization pada setiap channel ===
r_eq = cv2.equalizeHist(r)
g_eq = cv2.equalizeHist(g)
b_eq = cv2.equalizeHist(b)

# === 4. Gabungkan kembali channel hasil equalization ===
img_eq = cv2.merge((r_eq, g_eq, b_eq))

# === 5. Tampilkan hasil ===
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(img_rgb)
plt.title('Original RGB Image')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(img_eq)
plt.title('Equalized RGB Image (Per Channel)')
plt.axis('off')

# === 6. Histogram per channel sebelum dan sesudah ===
colors = ('r', 'g', 'b')
channels_orig = (r, g, b)
channels_eq = (r_eq, g_eq, b_eq)

plt.subplot(2, 2, 3)
for ch, color in zip(channels_orig, colors):
    plt.hist(ch.ravel(), 256, [0, 256], color=color, alpha=0.6)
plt.title('Histogram - Original RGB')
plt.xlim([0, 256])

plt.subplot(2, 2, 4)
for ch, color in zip(channels_eq, colors):
    plt.hist(ch.ravel(), 256, [0, 256], color=color, alpha=0.6)
plt.title('Histogram - Equalized RGB')
plt.xlim([0, 256])

plt.tight_layout()
plt.show()
