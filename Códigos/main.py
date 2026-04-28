import os
from utils import preparar_matrizes, criar_dir, robust_norm
import experiments as exp

CONFIGURACOES = [
    {
        "nome_saida": "divided_square_4",
        "sintetica_path": "../Images/Digitais/divided_square_4.png",
        "capturada_path": ["../Images/Recortadas/1-1Otsu.JPG", "../Images/Recortadas/1-2Otsu.JPG", "../Images/Recortadas/1-3Otsu.JPG"],
        "regiao_lisa": slice(40, 80),
        "faixa_linhas": slice(123, 133), "faixa_colunas": slice(100, 150),
        "eixo_borda": "horizontal", "homogenea": False, "rotacionar_180": False
    },
    {
        "nome_saida": "divided_square_16",
        "sintetica_path": "../Images/Digitais/divided_square_16.png",
        "capturada_path": ["../Images/Recortadas/5-1Otsu.JPG", "../Images/Recortadas/5-2Otsu.JPG", "../Images/Recortadas/5-3Otsu.JPG"],
        "regiao_lisa": slice(20, 100),
        "faixa_linhas": slice(123, 133), "faixa_colunas": slice(100, 150),
        "eixo_borda": "horizontal", "homogenea": False, "rotacionar_180": False
    },
    {
        "nome_saida": "mini_square",
        "sintetica_path": "../Images/Digitais/mini_square.png",
        "capturada_path": ["../Images/Recortadas/2-1Otsu.JPG", "../Images/Recortadas/2-2Otsu.JPG", "../Images/Recortadas/2-3Otsu.JPG"],
        "regiao_lisa": slice(40, 80),
        "faixa_linhas": slice(50, 60), "faixa_colunas": slice(100, 150),
        "eixo_borda": "horizontal", "homogenea": False, "rotacionar_180": True
    },
    {
        "nome_saida": "two_colors",
        "sintetica_path": "../Images/Digitais/two_colors.png",
        "capturada_path": ["../Images/Recortadas/3-1Otsu.JPG", "../Images/Recortadas/3-2Otsu.JPG", "../Images/Recortadas/3-3Otsu.JPG"],
        "regiao_lisa": slice(40, 80),
        "faixa_linhas": slice(100, 150), "faixa_colunas": slice(123, 133),
        "eixo_borda": "vertical", "homogenea": False, "rotacionar_180": True
    },
    {
        "nome_saida": "single_color",
        "sintetica_path": "../Images/Digitais/single_color.png",
        "capturada_path": ["../Images/Recortadas/4-1Otsu.JPG", "../Images/Recortadas/4-2Otsu.JPG", "../Images/Recortadas/4-3Otsu.JPG"],
        "regiao_lisa": slice(100, 150),
        "faixa_linhas": None, "faixa_colunas": None,
        "eixo_borda": "horizontal", "homogenea": True, "rotacionar_180": False
    }
]

BASE_DIR = "Resultados_Numpy_Puro"
BASE_DIR = "Resultados_Numpy_Puro"

for cfg in CONFIGURACOES:
    nome = cfg["nome_saida"]
    # Criação garantida de pastas
    d1 = criar_dir(BASE_DIR, "Exp1", nome)
    d2 = criar_dir(BASE_DIR, "Exp2", nome)
    d3 = criar_dir(BASE_DIR, "Exp3", nome)
    d4 = criar_dir(BASE_DIR, "Exp4", nome)
    d5 = criar_dir(BASE_DIR, "Exp5", nome)
    dr = criar_dir(BASE_DIR, "Relatorios", nome)

    for i, path in enumerate(cfg["capturada_path"]):
        idx = f"Captura_{i+1}"
        f, g = preparar_matrizes(cfg["sintetica_path"], path, cfg["rotacionar_180"])
        
        mae, ssim = exp.exp1_analise_diferenca(f, g, os.path.join(d1, idx))
        fatia = exp.exp2_perfil_borda(f, g, cfg, os.path.join(d2, idx)) if not cfg["homogenea"] else None
        mod, par = exp.exp3_estatistica_ruido(f, g, cfg, os.path.join(d3, idx))
        mse, psnr, kl = exp.exp4_validacao_simulada(f, g, mod, par, os.path.join(d4, idx))
        dx = exp.exp5_desfoque_esf(fatia, os.path.join(d5, idx)) if fatia is not None else 0

        with open(os.path.join(dr, f"{idx}.txt"), "w") as t:
            t.write(f"MAE: {mae:.2f} | SSIM: {ssim:.4f}\nMSE: {mse:.2f} | KL: {kl:.4f}\nDX: {dx:.2f}")