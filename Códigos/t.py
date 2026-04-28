import numpy as np
from PIL import Image
import os
import matplotlib.pyplot as plt

os.makedirs("e:\\Artigos\\DesafiosPDI\\Images\\Raw", exist_ok=True)
os.makedirs("e:\\Artigos\\DesafiosPDI\\Images\\Resultados", exist_ok=True)

for i in range(1, 6):
    os.makedirs(f"e:\\Artigos\\DesafiosPDI\\Images\\Resultados\\Ex{i}", exist_ok=True)
    for j in ["divided_square_4", "divided_square_16", "mini_square", "two_colors", "single_color"]:
        os.makedirs(f"e:\\Artigos\\DesafiosPDI\\Images\\Resultados\\Ex{i}\\{j}", exist_ok=True)

def abrir_imagem(f_path):
    img = Image.open(f_path).convert("L")
    return np.array(img)

def recortar_imagem(f_path, size):
    img = Image.open(f_path).convert("L")
    img_array = np.array(img)
    
    height, width = img_array.shape

    if height <= size or width <= size:
        raise ValueError(f"A imagem {f_path} é menor que o tamanho de recorte {size}x{size}.")

    start_y = (height - size) // 2
    start_x = (width - size) // 2
    
    cropped_array = img_array[start_y:start_y + size, start_x:start_x + size].astype(np.uint8)
    return cropped_array

def normalizar_intensidade(img_array):
    img_norm = []
    vmin, vmax = np.min(img_array), np.max(img_array)
    if vmax - vmin < 1e-5:
        img_norm = img_array - vmin
    else:
        img_norm = (img_array - vmin) / (vmax - vmin) * 255
    return np.round(img_norm).astype(np.uint8)

def abrir_raw(f_path):
    return np.fromfile(f_path, dtype=np.uint8).reshape((256, 256))

def save_raw(img_array, path):
    img_array.astype(np.uint8).tofile(path)

def modelo_ruido_aproximado(n):
    counts, bins = np.histogram(n, bins=256, density=True)
    center = (bins[:-1] + bins[1:]) / 2

    n_mu = np.mean(n)
    n_std = np.std(n)
    n_me = np.median(n)
    n_scale = np.mean(np.abs(n - np.median(n)))
    n_min, n_max = np.min(n), np.max(n)

    pdf_gauss = (1.0 / (n_std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((center - n_mu) / n_std)**2)
    mse_gauss = np.mean((counts - pdf_gauss)**2)

    pdf_laplace = (1.0 / (2 * n_scale)) * np.exp(-np.abs(center - n_me) / n_scale)
    mse_laplace = np.mean((counts - pdf_laplace)**2)

    pdf_uniform = np.ones_like(center) / (n_max - n_min + 1e-8)
    mse_uniform = np.mean((counts - pdf_uniform)**2)

    modelos = {"Gaussiano": mse_gauss, "Laplaciano": mse_laplace, "Uniforme": mse_uniform}
    vencedor = min(modelos, key=modelos.get)

    if vencedor == "Gaussiano":
        return vencedor, (n_mu, n_std), pdf_gauss
    elif vencedor == "Laplaciano":
        return vencedor, (n_me, n_scale), pdf_laplace
    else:
        return vencedor, (n_min, n_max), pdf_uniform

def experimento_1(f, g, img_id):
    # Cálculo da diferença absoluta: d(x,y) = |f(x,y) - g(x,y)|
    d = np.abs(f.astype(np.int16) - g.astype(np.int16)).astype(np.uint8)

    # --- IMAGEM 1: Comparativo (Ideal vs Capturada) ---
    fig1, axes1 = plt.subplots(1, 2, figsize=(10, 5))

    axes1[0].imshow(f, cmap='gray', vmin=0, vmax=255)
    axes1[0].set_title('Imagem Ideal')
    axes1[0].axis('off')

    axes1[1].imshow(g, cmap='gray', vmin=0, vmax=255)
    axes1[1].set_title('Imagem Capturada')
    axes1[1].axis('off')

    # Salvando o comparativo de lado a lado
    plt.savefig(f"e:\\Artigos\\DesafiosPDI\\Images\\Resultados\\Ex1\\{SAVE_PATH}\\Ex1_{img_id}_Comp.png")
    plt.close(fig1) 

    # --- IMAGEM 2: Mapa de Diferença ---
    plt.figure(figsize=(6, 5))
    
    # Usando o colormap 'bwr' (Blue-White-Red) para destacar as discrepâncias
    cax = plt.imshow(d, cmap='bwr', vmin=0, vmax=255)
    plt.title('Mapa de Diferença (Magnitude do Erro)')
    plt.axis('off')
    plt.colorbar(cax, fraction=0.046, pad=0.04)

    # Salvando apenas o mapa de diferença
    plt.savefig(f"e:\\Artigos\\DesafiosPDI\\Images\\Resultados\\Ex1\\{SAVE_PATH}\\Ex1_{img_id}_Diff.png")
    plt.close()

def experimento_2(f, g, linhas: tuple[int, int], orientacao = 0, img_id = None):
    f_n = f[linhas[0]:linhas[1], :] if orientacao == 0 else f[:, linhas[0]:linhas[1]]
    g_n = g[linhas[0]:linhas[1], :] if orientacao == 0 else g[:, linhas[0]:linhas[1]]

    if orientacao not in [0, 1]:
        orientacao = 0

    g_mean = np.mean(g_n, axis=orientacao)
    f_mean = np.mean(f_n, axis=orientacao)

    plt.plot(f_mean, label="Ideal")
    plt.plot(g_mean, label="Real")
    plt.xlabel(['Colunas', 'Linhas'][orientacao]); plt.ylabel("Intensidade Média"); 
    plt.title(f"Perfil de Intensidade na Faixa de {['Linhas', 'Colunas'][orientacao]} ({linhas[0]}-{linhas[1]})");
    plt.legend()
    plt.grid(True)

    plt.savefig(f"e:\\Artigos\\DesafiosPDI\\Images\\Resultados\\Ex2\\{SAVE_PATH}\\Ex2_{img_id}.png")
    plt.close()

    return g_mean

def experimento_3(f, g, regiao_lisa: tuple[int, int], img_id):
    f_liso = f[regiao_lisa[0]:regiao_lisa[1], regiao_lisa[0]:regiao_lisa[1]]
    g_liso = g[regiao_lisa[0]:regiao_lisa[1], regiao_lisa[0]:regiao_lisa[1]]

    n = (g_liso.astype(np.float32) - f_liso.astype(np.float32)).flatten()

    x_pdf = np.linspace(np.min(n), np.max(n), 256)

    vencedor, variaveis, pdf = modelo_ruido_aproximado(n)
    
    plt.hist(n, bins=50, density=True)
    plt.plot(x_pdf, pdf, label=f"{vencedor} Ajustado")
    plt.title("Histograma do Ruído na Região Lisa")
    plt.xlabel("Valor do Ruído"); plt.ylabel("Densidade de Probabilidade")
    plt.grid(True)

    plt.savefig(f"e:\\Artigos\\DesafiosPDI\\Images\\Resultados\\Ex3\\{SAVE_PATH}\\Ex3_{img_id}.png")
    plt.close()

    return vencedor, variaveis

def experimento_4(f, g, modelo, params, img_id):
    np.random.seed(42)

    if modelo == "Gaussiano":
        noise = np.random.normal(*params, f.shape)
    elif modelo == "Laplaciano":
        noise = np.random.laplace(*params, f.shape)
    else:
        noise = np.random.uniform(*params, f.shape)

    g_simulado = np.clip(f.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    mse = np.mean((g.astype(np.float32) - g_simulado.astype(np.float32))**2)
    psnr = 10 * np.log10(255**2 / (mse + 1e-10))

    p_hist = np.histogram(g.flatten(), bins=50, density=True)[0] + 1e-10
    q_hist = np.histogram(g_simulado.flatten(), bins=50, density=True)[0] + 1e-10
    kl_divergence = np.sum(p_hist * np.log(p_hist / q_hist))

    #with open(f"e:\\Artigos\\DesafiosPDI\\Images\\Resultados\\Ex4\\{SAVE_PATH}\\Ex4_{img_id}.txt", "w") as f_out:
    #    f_out.write(f"Modelo: {modelo}\n")
    #    f_out.write(f"Parâmetros: {params}\n")
    #   f_out.write(f"MSE: {mse:.4f}\n")
    #   f_out.write(f"PSNR: {psnr:.2f} dB\n")
    #   f_out.write(f"Divergência KL: {kl_divergence:.4f}\n")

def experimento_5(perfil_borda, img_id):
    esf = (perfil_borda - np.min(perfil_borda)) / (np.max(perfil_borda) - np.min(perfil_borda) + 1e-8)
    x = np.arange(len(esf))

    indices_10 = np.where(esf >= 0.1)[0]
    indices_90 = np.where(esf >= 0.9)[0]

    if len(indices_10) > 0 and len(indices_90) > 0:
        x_10 = indices_10[0]
        x_90 = indices_90[0]
        delta_x = x_90 - x_10

    lsf = np.gradient(esf)

    plt.plot(x, esf, label="ESF")
    plt.plot(x, lsf, label="LSF")

    plt.axhline(0.1, color='red', linestyle='--', label='10%')
    plt.axhline(0.9, color='green', linestyle='--', label='90%')
    plt.xlabel("Posição ao Longo da Borda")
    plt.ylabel("Valor Normalizado")
    plt.title("Função de Resposta ao Escalão (ESF) e LSF")
    plt.legend()
    plt.grid(True)

    plt.savefig(f"e:\\Artigos\\DesafiosPDI\\Images\\Resultados\\Ex5\\{SAVE_PATH}\\Ex5_{img_id}.png")
    plt.close()

    with open(f"e:\\Artigos\\DesafiosPDI\\Images\\Resultados\\Ex5\\{SAVE_PATH}\\Ex5_{img_id}.txt", "w") as f_out:
        f_out.write(f"Delta X (Largura a 10%-90%): {delta_x:.2f} pixels\n")
        f_out.write(f"Delta X = {x_90} - {x_10}\n")

    return delta_x, lsf, x_10, x_90

X = 3
F = abrir_raw(f"e:\\Artigos\\DesafiosPDI\\Images\\Raw\\{X}.raw")
SAVE_PATH = "two_colors"

for i in range(1, 4):
    G = abrir_raw(f"e:\\Artigos\\DesafiosPDI\\Images\\Raw\\{X}-{i}.raw")
    experimento_1(F, G, img_id=f"{X}-{i}")
    perfil_borda = experimento_2(F, G, linhas=(100, 110), orientacao=1, img_id=f"{X}-{i}")
    vencedor, parametros = experimento_3(F, G, regiao_lisa=(10, 30), img_id=f"{X}-{i}")
    experimento_4(F, G, modelo=vencedor, params=parametros, img_id=f"{X}-{i}")
    experimento_5(perfil_borda, img_id=f"{X}-{i}")
