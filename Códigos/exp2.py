import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, kstest

# ─────────────────────────────────────────────
#  CARREGAMENTO DAS IMAGENS
# ─────────────────────────────────────────────

def carregar_imagens(path_f, path_g):
    """
    Carrega f(x,y) (sintética) e g(x,y) (capturada) em escala de cinza float32.
    Redimensiona g para o tamanho de f, se necessário.
    """
    f_raw = cv2.imread(path_f, cv2.IMREAD_GRAYSCALE)
    g_raw = cv2.imread(path_g, cv2.IMREAD_GRAYSCALE)

    if f_raw is None:
        raise FileNotFoundError(f"Não foi possível abrir: {path_f}")
    if g_raw is None:
        raise FileNotFoundError(f"Não foi possível abrir: {path_g}")

    # Alinhar dimensões (Experimento 1 - passo 1)
    if f_raw.shape != g_raw.shape:
        g_raw = cv2.resize(g_raw, (f_raw.shape[1], f_raw.shape[0]),
                           interpolation=cv2.INTER_LINEAR)

    f = f_raw.astype(np.float32)
    g = g_raw.astype(np.float32)

    return f, g


# ─────────────────────────────────────────────
#  EXPERIMENTO 1
# ─────────────────────────────────────────────

def experimento1(f, g, imgNumber):
    """
    d(x,y) = g(x,y) - f(x,y)
    Visualiza discrepâncias entre imagem sintética e capturada.
    """
    print("=" * 55)
    print(f"EXPERIMENTO 1 — Diferença entre modelo ideal e real IMAGE {imgNumber}")
    print("=" * 55)

    # Normalizar para [0, 255] (mesma escala de intensidade)
    f_norm = cv2.normalize(f, None, 0, 255, cv2.NORM_MINMAX)
    g_norm = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX)

    d = g_norm.astype(np.float32) - f_norm.astype(np.float32)

    mae = np.abs(d).mean()

    with open(f"Dados-Image-{imgNumber}.txt", "a", encoding="utf-8") as file:
        file.write(f""" \nEXPERIMENTO 1 — Diferença entre modelo ideal e real
          MAE  (erro médio absoluto): {mae:.3f}
          Std  (desvio padrão de d):  {d.std():.3f}
          Min / Max de d:  {d.min():.1f} / {d.max():.1f}""")
        file.close()

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle("Experimento 1 — Diferença ideal × real", fontsize=13)

    axes[0].imshow(f_norm, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("f(x,y) — Sintética")
    axes[0].axis("off")

    axes[1].imshow(g_norm, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("g(x,y) — Capturada")
    axes[1].axis("off")

    im = axes[2].imshow(d, cmap="bwr", vmin=-60, vmax=60)
    axes[2].set_title("d(x,y) = g − f")
    axes[2].axis("off")
    plt.colorbar(im, ax=axes[2], fraction=0.046)

    im2 = axes[3].imshow(np.abs(d), cmap="hot")
    axes[3].set_title("|d(x,y)| — Discrepâncias")
    axes[3].axis("off")
    plt.colorbar(im2, ax=axes[3], fraction=0.046)

    plt.tight_layout()
    plt.savefig(f"comparativos/exp1_diferenca-{imgNumber}.png", dpi=120)
    plt.close()

    return d, f_norm, g_norm


# ─────────────────────────────────────────────
#  EXPERIMENTO 2
# ─────────────────────────────────────────────

def detectar_borda_mais_forte(f):
    """Retorna (linha, coluna) do pixel com maior gradiente horizontal em f."""
    grad = cv2.Sobel(f.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    idx = np.unravel_index(np.argmax(np.abs(grad)), grad.shape)
    return int(idx[0]), int(idx[1])


def experimento2(f, g, imgNumber):
    """
    Extrai ESF perpendicular à borda mais forte detectada automaticamente.
    Compara degrau ideal (f) com transição suavizada (g).
    """
    print("=" * 55)
    print(f"EXPERIMENTO 2 — Suavização de bordas IMAGE {imgNumber}")
    print("=" * 55)

    linha, col_borda = detectar_borda_mais_forte(f)

    with open(f"Dados-Image-{imgNumber}.txt", "a", encoding="utf-8") as file:
        file.write(f""" \nEXPERIMENTO 2 — Suavização de bordas 
         Borda detectada: linha={linha}, col≈{col_borda}""")
        file.close()
    perfil_f = f[linha, :].astype(np.float64)
    perfil_g = g[linha, :].astype(np.float64)

    def norm01(p):
        mn, mx = p.min(), p.max()
        return (p - mn) / (mx - mn + 1e-9)

    pf = norm01(perfil_f)
    pg = norm01(perfil_g)

    janela = min(40, col_borda, f.shape[1] - col_borda - 1)
    x0, x1 = col_borda - janela, col_borda + janela
    x_zoom = np.arange(x0, x1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle("Experimento 2 — Suavização de bordas", fontsize=13)

    axes[0].plot(pf, label="f(x,y) — ideal", color="blue", lw=2)
    axes[0].plot(pg, label="g(x,y) — capturada", color="red", lw=1.5, alpha=0.8)
    axes[0].axvline(col_borda, color="gray", linestyle="--", lw=1)
    axes[0].set_title(f"Perfil completo — linha {linha}")
    axes[0].set_xlabel("Coluna (pixel)")
    axes[0].set_ylabel("Intensidade normalizada")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x_zoom, pf[x0:x1], "b-o", markersize=4, label="Ideal (degrau)")
    axes[1].plot(x_zoom, pg[x0:x1], "r-s", markersize=4, label="Capturada (suavizada)")
    axes[1].set_title("Zoom — região da borda")
    axes[1].set_xlabel("Coluna (pixel)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"comparativos/exp2_borda-{imgNumber}.png", dpi=120)
    plt.close()

    return linha, col_borda


# ─────────────────────────────────────────────
#  EXPERIMENTO 3
# ─────────────────────────────────────────────

def experimento3(f, g, imgNumber):
    """
    n(x,y) = g(x,y) - f(x,y)
    Analisa histograma e ajusta modelo probabilístico.
    """
    print("=" * 55)
    print(f"EXPERIMENTO 3 — Identificação e modelagem do ruído IMAGE {imgNumber}")
    print("=" * 55)

    n = g.astype(np.float32) - f.astype(np.float32)
    n_flat = n.flatten()

    media = float(n_flat.mean())
    std   = float(n_flat.std())

    n_pad = (n_flat - media) / (std + 1e-9)
    stat_ks, p_ks = kstest(n_pad, "norm")
    modelo = "Gaussiano" if p_ks > 0.05 else "Não-Gaussiano (verificar cauda)"

    with open(f"Dados-Image-{imgNumber}.txt", "a", encoding="utf-8") as file:
        file.write(f""" \nEXPERIMENTO 3 — Identificação e modelagem do ruído IMAGE
          Média:          {media:.4f}
          Desvio padrão:  {std:.4f}
          Assimetria:     {float(((n_flat - media) ** 3).mean() / (std ** 3 + 1e-9)):.4f}
          Curtose:        {float(((n_flat - media) ** 4).mean() / (std ** 4 + 1e-9) - 3):.4f}
          Teste K-S: estatística={stat_ks:.4f}, p={p_ks:.4f}  →  {modelo} """)
        file.close()


    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Experimento 3 — Modelagem do ruído n(x,y)", fontsize=13)

    axes[0].imshow(n, cmap="gray")
    axes[0].set_title("n(x,y) = g − f")
    axes[0].axis("off")

    axes[1].hist(n_flat, bins=100, density=True,
                 color="steelblue", alpha=0.7, label="Histograma")
    x_lin = np.linspace(n_flat.min(), n_flat.max(), 400)
    axes[1].plot(x_lin, norm.pdf(x_lin, media, std), "r-", lw=2,
                 label=f"Gauss(μ={media:.1f}, σ={std:.1f})")
    axes[1].set_title("Histograma vs. Gaussiana")
    axes[1].set_xlabel("Valor de n")
    axes[1].set_ylabel("Densidade")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    probs = np.linspace(0.01, 0.99, 500)
    q_teo = norm.ppf(probs, media, std)
    q_emp = np.quantile(n_flat, probs)
    axes[2].scatter(q_teo, q_emp, s=5, alpha=0.4, color="navy")
    lim = max(np.abs(q_teo).max(), np.abs(q_emp).max())
    axes[2].plot([-lim, lim], [-lim, lim], "r--", lw=1.5, label="Linha ideal")
    axes[2].set_title("Q-Q Plot (Gaussiano)")
    axes[2].set_xlabel("Quantis teóricos")
    axes[2].set_ylabel("Quantis empíricos")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"comparativos/exp3_ruido-{imgNumber}.png", dpi=120)
    plt.close()

    return media, std


# ─────────────────────────────────────────────
#  EXPERIMENTO 4
# ─────────────────────────────────────────────

def experimento4(f, g, media_ruido, std_ruido, imgNumber):
    """
    Gera g_s = f + n_s e compara com g real via MSE e PSNR.
    """
    print("=" * 55)
    print(f"EXPERIMENTO 4 — Simulação de degradação IMAGE {imgNumber}")
    print("=" * 55)

    ns = np.random.normal(media_ruido, std_ruido, f.shape).astype(np.float32)
    gs = np.clip(f + ns, 0, 255).astype(np.float32)

    def mse(a, b):
        return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))

    def psnr(a, b, max_val=255.0):
        return 10 * np.log10(max_val ** 2 / (mse(a, b) + 1e-10))

    with open(f"Dados-Image-{imgNumber}.txt", "a", encoding="utf-8") as file:
        file.write(f""" \nEXPERIMENTO 4 — Simulação de degradação
          g  vs f  →  MSE: {mse(g, f):.3f}  |  PSNR: {psnr(g, f):.2f} dB
          g_s vs f →  MSE: {mse(gs, f):.3f}  |  PSNR: {psnr(gs, f):.2f} dB
          g  vs g_s →  MSE: {mse(g, gs):.3f}  |  PSNR: {psnr(g, gs):.2f} dB""")
        file.close()

    residuo = g.astype(np.float32) - gs.astype(np.float32)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle("Experimento 4 — Validação do modelo de degradação", fontsize=13)

    for ax, img, titulo in zip(
        axes,
        [f, g, gs, residuo],
        ["f(x,y) — ideal",
         f"g(x,y) — realPSNR={psnr(g, f):.1f} dB",
         f"g_s(x,y) — simuladaPSNR={psnr(gs, f):.1f} dB",
         "g − g_s (resíduo)"]
    ):
        ax.imshow(img, cmap="gray")
        ax.set_title(titulo, fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(f"comparativos/exp4_degradacao-{imgNumber}.png", dpi=120)
    plt.close()


# ─────────────────────────────────────────────
#  EXPERIMENTO 5
# ─────────────────────────────────────────────

def experimento5(f, g, linha, col_borda, imgNumber):
    """
    Extrai ESF e calcula Δx = x_90% - x_10%.
    Deriva ESF → LSF para visualizar h(x,y).
    """
    print("=" * 55)
    print(f"EXPERIMENTO 5 — Estimativa do desfoque (ESF / LSF) IMAGE {imgNumber}")
    print("=" * 55)

    # Suavizar perfil para reduzir ruído antes de calcular ESF
    perfil_bruto = g[linha, :].astype(np.float32)
    perfil_esf = cv2.GaussianBlur(
        perfil_bruto.reshape(1, -1), (1, 9), 0
    ).flatten().astype(np.float64)

    # Normalizar ESF [0, 1]
    vmin, vmax = perfil_esf.min(), perfil_esf.max()
    esf_norm = (perfil_esf - vmin) / (vmax - vmin + 1e-9)

    # Janela ao redor da borda
    janela = max(2, min(50, col_borda, g.shape[1] - col_borda - 1))
    x0, x1 = col_borda - janela, col_borda + janela
    esf_local = esf_norm[x0:x1].copy()
    x_local   = np.arange(x0, x1)

    if len(esf_local) == 0:
        print("  [ERRO] Janela ESF vazia. Borda muito próxima da extremidade.")
        return

    # Garantir que a transição seja de subida (low → high)
    if esf_local[-1] < esf_local[0]:
        esf_local = 1.0 - esf_local

    # Interpolação para x_10% e x_90%
    idx_sorted = np.argsort(esf_local)
    esf_s = esf_local[idx_sorted]
    x_s   = x_local[idx_sorted].astype(np.float64)
    x_10  = float(np.interp(0.10, esf_s, x_s))
    x_90  = float(np.interp(0.90, esf_s, x_s))
    delta_x = abs(x_90 - x_10)

    with open(f"Dados-Image-{imgNumber}.txt", "a", encoding="utf-8") as file:
        file.write(f""" \nEXPERIMENTO 5 — Estimativa do desfoque (ESF / LSF)
          Linha analisada:  {linha}
          Coluna da borda:  {col_borda}
          x_10% = {x_10:.2f} px  |  x_90% = {x_90:.2f} px
          Δx (largura de transição 10-90%) = {delta_x:.2f} pixels
          σ equivalente (Gauss) ≈ {delta_x / 2.563:.2f} px""")
        file.close()

    # LSF = derivada da ESF
    lsf = np.gradient(esf_norm)

    # Perfil ideal normalizado para referência
    pf_norm = f[linha, :].astype(np.float64)
    pf_norm = (pf_norm - pf_norm.min()) / (pf_norm.max() - pf_norm.min() + 1e-9)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Experimento 5 — ESF e LSF do sistema", fontsize=13)

    axes[0].plot(pf_norm, "b--", lw=1.5, alpha=0.7, label="f — ideal (degrau)")
    axes[0].plot(esf_norm, "r-",  lw=1.5, label="g — ESF capturada")
    axes[0].axvline(col_borda, color="gray", linestyle=":", lw=1)
    axes[0].set_title("ESF — perfil completo")
    axes[0].set_xlabel("Coluna (pixel)")
    axes[0].set_ylabel("Intensidade normalizada")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x_local, esf_local, "r-o", markersize=3, label="ESF (zoom)")
    axes[1].axhline(0.10, color="orange", linestyle=":", lw=1.5, label="10%")
    axes[1].axhline(0.90, color="green",  linestyle=":", lw=1.5, label="90%")
    axes[1].axvline(x_10, color="orange", linestyle="--", lw=1.2)
    axes[1].axvline(x_90, color="green",  linestyle="--", lw=1.2)
    axes[1].annotate(
        f"Δx = {delta_x:.1f} px",
        xy=((x_10 + x_90) / 2, 0.50),
        ha="center", fontsize=10, color="black",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7)
    )
    axes[1].set_title(f"ESF zoom — Δx = {delta_x:.1f} px")
    axes[1].set_xlabel("Coluna (pixel)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(lsf, color="darkred", lw=1.5)
    axes[2].axvline(col_borda, color="gray", linestyle="--", lw=1)
    axes[2].set_title("LSF = d(ESF)/dx")
    axes[2].set_xlabel("Coluna (pixel)")
    axes[2].set_ylabel("Amplitude")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"comparativos/exp5_esf_lsf-{imgNumber}.png", dpi=120)
    plt.close()


if __name__ == "__main__":

    os.makedirs("comparativos", exist_ok=True)

    # Loop para as 5 imagens sintéticas (1 a 5)
    for imgNumber, imgName in enumerate(["divided_square_4.png", "divided_square_16.png", "two_colors.png", "single_color.png", "mini_square.png"], start=1):
        
        # Caminho da Sintética (Ex: imagens/1-Synth.png)
        path_f = f"../Images/Digitais/{imgName}"
        
        # Loop para as 3 capturas de cada imagem sintética (1 a 3)
        for capNumber in range(1, 4):
            
            # Caminho da Capturada (Ex: imagens/1-1Otsu.JPG)
            path_g = f"../Images/Recortadas/{imgNumber}-{capNumber}Otsu.JPG"
            
            # Cria um ID único para nomear os relatórios e gráficos (Ex: "1-1", "1-2")
            id_experimento = f"{imgNumber}-{capNumber}"

            print(f"\n>>> Processando Par: Sintética {imgNumber} vs Captura {id_experimento}")
            
            try:
                f, g = carregar_imagens(path_f, path_g)
            except FileNotFoundError as e:
                print(f"  [ERRO] {e}")
                continue # Pula para a próxima se o arquivo faltar

            # Remove o arquivo de texto anterior, se existir, usando o novo ID
            arquivo_dados = f"Dados-Image-{id_experimento}.txt"
            if os.path.exists(arquivo_dados):
                os.remove(arquivo_dados)

            np.random.seed(42)

            # Passamos o 'id_experimento' no lugar de 'imgNumber' para que as funções
            # salvem os arquivos com nomes únicos (ex: exp1_diferenca-1-1.png)
            d, f_norm, g_norm = experimento1(f, g, id_experimento)
            linha, col_borda  = experimento2(f, g, id_experimento)
            media_n, std_n    = experimento3(f, g, id_experimento)
            experimento4(f, g, media_n, std_n, id_experimento)
            experimento5(f, g, linha, col_borda, id_experimento)
