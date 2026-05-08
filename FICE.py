import cv2
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

# 1. Load citra grayscale
image = cv2.imread('citra.jpg', cv2.IMREAD_GRAYSCALE)
if image is None:
    print("Gagal membaca citra")
    exit()

# 2. Definisi variabel fuzzy
pixel = ctrl.Antecedent(np.arange(0, 256, 1), 'pixel')
output = ctrl.Consequent(np.arange(0, 256, 1), 'output')

# 3. Membership function input
pixel['dark'] = fuzz.trimf(pixel.universe, [0, 0, 127])
pixel['gray'] = fuzz.trimf(pixel.universe, [0, 127, 255])
pixel['bright'] = fuzz.trimf(pixel.universe, [127, 255, 255])

# 4. Membership function output
output['darker'] = fuzz.trimf(output.universe, [0, 0, 127])
output['medium'] = fuzz.trimf(output.universe, [0, 127, 255])
output['brighter'] = fuzz.trimf(output.universe, [127, 255, 255])

# 5. Fuzzy rules
rule1 = ctrl.Rule(pixel['dark'], output['darker'])
rule2 = ctrl.Rule(pixel['gray'], output['medium'])
rule3 = ctrl.Rule(pixel['bright'], output['brighter'])

# 6. Sistem fuzzy
fuzzy_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
fuzzy_sim = ctrl.ControlSystemSimulation(fuzzy_ctrl)

# 7. Proses citra pixel per pixel
enhanced = np.zeros_like(image)

for i in range(image.shape[0]):
    for j in range(image.shape[1]):
        fuzzy_sim.input['pixel'] = image[i, j]
        fuzzy_sim.compute()
        enhanced[i, j] = fuzzy_sim.output['output']

# 8. Visualisasi
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.title("Citra Asli")
plt.imshow(image, cmap='gray')
plt.axis('off')

plt.subplot(1,2,2)
plt.title("Fuzzy Enhancement (FIS)")
plt.imshow(enhanced, cmap='gray')
plt.axis('off')
plt.show()
# 9. Simpan hasil
cv2.imwrite('hasil_fuzzy_fis.jpg', enhanced) 
