import os
import numpy as np
import matplotlib.pyplot as plt

def criar_dir(base, exp, nome_ideal):
    caminho = os.path.join(base, exp, nome_ideal)
    if not os.path.exists(caminho):
        os.makedirs(caminho)
    return caminho

def robust_norm(img):
    vmin, vmax = np.min(img), np.max(img)
    return img - vmin if (vmax - vmin) < 1e-4 else (img - vmin) / (vmax - vmin)

def preparar_matrizes(path_sin, path_cap, rot_180=False):
    f_orig = plt.imread(path_sin)
    if len(f_orig.shape) == 3: f_orig = np.mean(f_orig, axis=2)
    g_orig = plt.imread(path_cap)
    if len(g_orig.shape) == 3: g_orig = np.mean(g_orig, axis=2)
    
    if rot_180: g_orig = np.rot90(g_orig, 2)

    h, w = f_orig.shape
    best_mse, best_shift = float('inf'), (0, 0)
    f_c = f_orig[h//4:3*h//4, w//4:3*w//4]
    
    for dy in range(-10, 11):
        for dx in range(-10, 11):
            g_c = g_orig[h//4+dy : 3*h//4+dy, w//4+dx : 3*w//4+dx]
            mse = np.mean((f_c - g_c)**2)
            if mse < best_mse:
                best_mse, best_shift = mse, (dy, dx)
    
    dy, dx = best_shift
    g_aligned = np.roll(g_orig, (-dy, -dx), axis=(0, 1))
    sy, sx = h//2 - 128, w//2 - 128
    f = f_orig[sy:sy+256, sx:sx+256].astype(np.float32)
    g_raw = g_aligned[sy:sy+256, sx:sx+256].astype(np.float32)
    
    sf, sc = np.std(f), np.std(g_raw)
    g = (g_raw - np.mean(g_raw)) * (sf / (sc + 1e-8)) + np.mean(f)
    return f, np.clip(g, 0, 255)