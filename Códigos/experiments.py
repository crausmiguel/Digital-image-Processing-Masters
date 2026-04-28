import numpy as np
import matplotlib.pyplot as plt
from utils import robust_norm

def calcular_ssim(x, y):
    ux, uy = np.mean(x), np.mean(y)
    vx, vy = np.var(x), np.var(y)
    vxy = np.mean((x - ux) * (y - uy))
    c1, c2 = (0.01 * 255)**2, (0.03 * 255)**2
    return ((2*ux*uy + c1)*(2*vxy + c2)) / ((ux**2 + uy**2 + c1)*(vx + vy + c2))

def exp1_analise_diferenca(f, g, out_path):
    d = g - f
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].imshow(g, cmap="gray"); ax[1].imshow(d, cmap="bwr", vmin=-50, vmax=50)
    plt.savefig(f"{out_path}_Exp1.png"); plt.close()
    return np.mean(np.abs(d)), calcular_ssim(f, g)

def exp2_perfil_borda(f, g, cfg, out_path):
    axis = 0 if cfg['eixo_borda'] == 'horizontal' else 1
    pf = np.mean(f[cfg['faixa_linhas'], cfg['faixa_colunas']], axis=axis)
    pg = np.mean(g[cfg['faixa_linhas'], cfg['faixa_colunas']], axis=axis)
    pf, pg = robust_norm(pf), robust_norm(pg)
    plt.plot(pf, label="Ideal"); plt.plot(pg, label="Real"); plt.legend()
    plt.savefig(out_path); plt.close()
    return pg

def exp3_estatistica_ruido(f, g, cfg, out_path):
    n = (g[cfg['regiao_lisa'], cfg['regiao_lisa']] - f[cfg['regiao_lisa'], cfg['regiao_lisa']]).flatten()
    
    # MLE Gaussiano
    mu_g, std_g = np.mean(n), np.std(n)
    aic_g = 4 - 2 * np.sum(-0.5*np.log(2*np.pi*std_g**2) - ((n-mu_g)**2 / (2*std_g**2)))
    
    # MLE Laplaciano
    mu_l, b_l = np.median(n), np.mean(np.abs(n - np.median(n)))
    aic_l = 4 - 2 * np.sum(-np.log(2*b_l) - (np.abs(n-mu_l)/b_l))
    
    vencedor = "Gaussiano" if aic_g < aic_l else "Laplaciano"
    plt.hist(n, bins=50, density=True); plt.savefig(out_path); plt.close()
    return vencedor, (mu_g, std_g) if vencedor == "Gaussiano" else (mu_l, b_l)

def exp4_validacao_simulada(f, g, modelo, params, out_path):
    noise = np.random.normal(*params, f.shape) if modelo == "Gaussiano" else np.random.laplace(*params, f.shape)
    gs = np.clip(f + noise, 0, 255)
    mse = np.mean((g - gs)**2)
    p = np.histogram(g, bins=50, density=True)[0] + 1e-10
    q = np.histogram(gs, bins=50, density=True)[0] + 1e-10
    return mse, 10*np.log10(255**2/(mse+1e-10)), np.sum(p * np.log(p/q))

def exp5_desfoque_esf(fatia_g, out_path):
    esf = robust_norm(fatia_g)
    if esf[-1] < esf[0]: esf = 1.0 - esf
    i10, i90 = np.where(esf >= 0.1)[0][0], np.where(esf >= 0.9)[0][0]
    plt.plot(esf); plt.savefig(out_path); plt.close()
    return float(abs(i90 - i10))