import numpy as np
import matplotlib.pyplot as plt

img = np.fromfile("imagens/3-Captured.raw", dtype=np.uint8).reshape((256, 256))
plt.imshow(img, cmap='gray', vmin=0, vmax=255)
plt.show()
