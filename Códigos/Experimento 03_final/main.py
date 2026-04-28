import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# =========================
# CONFIG
# =========================

IMG_SIZE = 256
BASE_PATH = "../../Images/Correcao Gamma"


# =========================
# LEITURA RAW
# =========================

def carregar_raw(path):
    with open(path, 'rb') as f:
        img = np.fromfile(f, dtype=np.uint8)

    return img.reshape((IMG_SIZE, IMG_SIZE)).astype(np.float32)


# =========================
# REGIÕES (ENUNCIADO)
# =========================

def obter_regioes(f):
    p20, p50, p80 = np.percentile(f, [20, 50, 80])

    mask_escura = (f >= p20 - 10) & (f <= p20 + 10)
    mask_media  = (f >= p50 - 10) & (f <= p50 + 10)
    mask_clara  = (f >= p80 - 10) & (f <= p80 + 10)

    return [mask_escura, mask_media, mask_clara], ["Escura", "Média", "Clara"]


def media_regiao(img, mask):
    vals = img[mask]
    return np.mean(vals) if len(vals) > 0 else 0


# =========================
# ESTIMATIVA DE GAMMA
# =========================

def estimar_gamma(pares):
    num, den = 0.0, 0.0

    for f_val, g_val in pares:
        f_n = f_val / 255.0
        g_n = g_val / 255.0

        if f_n > 0 and g_n > 0:
            lf = np.log(f_n)
            lg = np.log(g_n)

            num += lf * lg
            den += lf * lf

    return num / den if den != 0 else 1.0


# =========================
# CORREÇÃO GAMA
# =========================

def corrigir_gamma(g, gamma):
    return np.clip((g / 255.0) ** (1 / gamma) * 255, 0, 255)


# =========================
# MÉTRICAS
# =========================

def mse(a, b):
    return np.mean((a - b) ** 2)


# =========================
# EXPERIMENTO
# =========================

def experimento(f, g, imgNumber):

    print("=" * 55)
    print(f"EXPERIMENTO 1 - Correção Gama | Image {imgNumber}")
    print("=" * 55)

    # -------------------------
    # 1. REGIÕES
    # -------------------------
    masks, nomes = obter_regioes(f)

    print("\nIntensidades médias por região:")
    pares = []

    for nome, mask in zip(nomes, masks):
        fm = media_regiao(f, mask)
        gm = media_regiao(g, mask)

        pares.append((fm, gm))
        print(f"{nome:10s} → f={fm:.2f}  g={gm:.2f}  (pixels={mask.sum()})")

    # -------------------------
    # 2. ESTIMAR GAMMA
    # -------------------------
    gamma = estimar_gamma(pares)
    print(f"\nGamma estimado: {gamma:.4f}")

    # -------------------------
    # 3. CORREÇÃO
    # -------------------------
    g_corr = corrigir_gamma(g, gamma)

    # -------------------------
    # 4. VALIDAÇÃO
    # -------------------------
    mse_before = mse(f, g)
    mse_after  = mse(f, g_corr)

    print(f"MSE antes : {mse_before:.2f}")
    print(f"MSE depois: {mse_after:.2f}")

    # -------------------------
    # SALVAR RESULTADOS TXT
    # -------------------------
    with open(f"Dados-Image-{imgNumber}.txt", "w", encoding="utf-8") as ftxt:
        ftxt.write("EXPERIMENTO - Correção Gama\n")
        ftxt.write(f"Gamma estimado: {gamma:.4f}\n")
        ftxt.write(f"MSE antes: {mse_before:.4f}\n")
        ftxt.write(f"MSE depois: {mse_after:.4f}\n")
        ftxt.write("\nPares (f, g):\n")

        for nome, (fm, gm) in zip(nomes, pares):
            ftxt.write(f"{nome}: f={fm:.2f}, g={gm:.2f}\n")

    # -------------------------
    # FIGURA PRINCIPAL
    # -------------------------
    fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(16, 5))

    ax1 = fig.add_subplot(axs[0])
    ax2 = fig.add_subplot(axs[1])
    ax3 = fig.add_subplot(axs[2])

    ax1.imshow(f, cmap='gray', vmin=0, vmax=255)
    ax1.set_title("f (Sintética)")
    ax1.axis('off')

    ax2.imshow(g, cmap='gray', vmin=0, vmax=255)
    ax2.set_title("g (Capturada)")
    ax2.axis('off')

    ax3.imshow(g_corr, cmap='gray', vmin=0, vmax=255)
    ax3.set_title("g' (Corrigida)")
    ax3.axis('off')

    plt.tight_layout()
    plt.savefig(f"{BASE_PATH}/gama-{imgNumber}-comp.png")
    plt.close()

    diff = np.abs(f - g_corr)
    fig, ax1 = plt.subplots(nrows=1, ncols=1, figsize=(5, 5))

    im = ax1.imshow(diff, cmap='hot', vmin=0, vmax=255)
    ax1.set_title("|f - g'|")
    ax1.axis('off')

    plt.colorbar(im, ax=ax1)
    plt.tight_layout()
    plt.savefig(f"{BASE_PATH}/gama-{imgNumber}-diff.png")
    plt.close()


    # -------------------------
    # SCATTER f vs g
    # -------------------------
    plt.figure(figsize=(5,5))

    for f_val, g_val in pares:
        plt.scatter(f_val, g_val, s=100)

    x = np.linspace(1,255,100)
    y = 255*(x/255)**gamma

    plt.plot(x,y,'r--', label=f'γ={gamma:.2f}')
    plt.plot([0,255],[0,255],'k:', label='ideal')

    plt.legend()
    plt.grid()
    plt.title("Relação f vs g")

    plt.savefig(f"{BASE_PATH}/gama-{imgNumber}_scatter.png")
    plt.close()

    # -------------------------
    # HISTOGRAMAS
    # -------------------------
    plt.figure(figsize=(6,4))

    plt.hist(f.ravel(), bins=50, alpha=0.5, label='f')
    plt.hist(g.ravel(), bins=50, alpha=0.5, label='g')
    plt.hist(g_corr.ravel(), bins=50, alpha=0.5, label="g'")

    plt.legend()
    plt.title("Histogramas")

    plt.savefig(f"{BASE_PATH}/gama-{imgNumber}_hist.png")
    plt.close()


# =========================
# MAIN
# =========================

if __name__ == "__main__":

    for i in range(1, 6):

        path_f = f"imagens/{i}-Synth.raw"
        path_g = f"imagens/{i}-Captured.raw"

        print(f"\n>>> Processando imagem {i}")

        f = carregar_raw(path_f)
        g = carregar_raw(path_g)

        experimento(f, g, i)