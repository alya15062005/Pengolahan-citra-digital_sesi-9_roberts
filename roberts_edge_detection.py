import imageio.v2 as imageio
import numpy as np
import matplotlib.pyplot as plt

# ============================
# 1. Load gambar
# ============================
img = imageio.imread('foto alya.jpeg')   
# Jika gambar berwarna, ubah ke grayscale
if img.ndim == 3:
    img_gray = np.dot(img[..., :3], [0.2989, 0.5870, 0.1140])
else:
    img_gray = img

# ============================
# 2. Definisi kernel Roberts
# ============================
roberts_x = np.array([[1, 0],
                      [0, -1]])

roberts_y = np.array([[0, 1],
                      [-1, 0]])

# ============================
# 3. Konvolusi manual Roberts
# ============================
def roberts_operator(image, kernel):
    h, w = image.shape
    kh, kw = kernel.shape
    out = np.zeros((h-1, w-1))

    for i in range(h-1):
        for j in range(w-1):
            region = image[i:i+2, j:j+2]
            out[i, j] = np.sum(region * kernel)

    return out

gx = roberts_operator(img_gray, roberts_x)
gy = roberts_operator(img_gray, roberts_y)

# Magnitude
edges = np.sqrt(gx**2 + gy**2)

# Normalisasi supaya rapi
edges = (edges / edges.max()) * 255

# ============================
# 4. Tampilkan hasil
# ============================
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.title("Grayscale")
plt.imshow(img_gray, cmap='gray')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title("Deteksi Tepi - Roberts")
plt.imshow(edges, cmap='gray')
plt.axis('off')

plt.show()
