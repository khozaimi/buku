import cv2
import numpy as np
import matplotlib.pyplot as plt

def perona_malik(img, num_iter=20, delta_t=0.25, kappa=30, option=1):
    img = img.astype(np.float32)
    h, w = img.shape

    for i in range(num_iter):
        # gradien tetangga
        nablaN = np.zeros_like(img)
        nablaS = np.zeros_like(img)
        nablaE = np.zeros_like(img)
        nablaW = np.zeros_like(img)

        nablaN[1:, :] = img[:-1, :] - img[1:, :]
        nablaS[:-1, :] = img[1:, :] - img[:-1, :]
        nablaE[:, :-1] = img[:, 1:] - img[:, :-1]
        nablaW[:, 1:] = img[:, :-1] - img[:, 1:]

        # fungsi konduktivitas
        if option == 1:
            cN = np.exp(-(nablaN / kappa)**2)
            cS = np.exp(-(nablaS / kappa)**2)
            cE = np.exp(-(nablaE / kappa)**2)
            cW = np.exp(-(nablaW / kappa)**2)

        elif option == 2:
            cN = 1 / (1 + (nablaN / kappa)**2)
            cS = 1 / (1 + (nablaS / kappa)**2)
            cE = 1 / (1 + (nablaE / kappa)**2)
            cW = 1 / (1 + (nablaW / kappa)**2)
        # update citra
        img = img + delta_t * (
            cN * nablaN +
            cS * nablaS +
            cE * nablaE +
            cW * nablaW
        )
    return img

# membaca citra
image = cv2.imread("image.jpg", 0)

# menerapkan PMD
filtered = perona_malik(image,
                        num_iter=20,
                        delta_t=0.25,
                        kappa=30)

# menampilkan hasil
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.title("Original")
plt.imshow(image, cmap='gray')
plt.axis("off")

plt.subplot(1,2,2)
plt.title("Perona Malik")
plt.imshow(filtered, cmap='gray')
plt.axis("off")

plt.show()
