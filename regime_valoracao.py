# -*- coding: utf-8 -*-
"""
Valor dos projetos sob risco de mudança de regime da cunha (seções 3.4 e 4.5; Tabelas 8 e 9; Gráfico 5).
Artigo: Controles chineses de exportação, cunha de preços e viabilidade das terras raras brasileiras (2020–2026) — Versão v8.

Reporta explicitamente o custo esperado do fundo garantidor em duas datas-base:
  - VP no início da produção (t = L), diretamente da equação (11);
  - VP em novembro de 2026 (t = 0), descontado à taxa r = 8% a.a. por L anos,
    permitindo comparação direta entre L = 0 e L = 2 na data de decisão da garantia.
"""
import numpy as np
from scipy.optimize import brentq

R = 0.08
TAX = 0.34
P = dict(NdPr=109.09, Dy=214.22, Tb=992.96)             # China, set./2026, US$/kg (nota da Tabela 6)
K_OFF = 1.15                                            # cunha pré-controle (1,1–1,2)
K_ON = {
    "A": dict(Dy=1640.0 / 214.22, Tb=3609.0 / 992.96),  # premissas Argus do FS de Carina
    "B": dict(Dy=2750.0 / 214.22, Tb=5500.0 / 992.96),  # cotações externas CIF Europa de fim de set./2026 (Quadro 2)
}

PRJ = {
    "Carina":   dict(feed=9.70e6, q=dict(NdPr=1191, Dy=156, Tb=27),     pay=0.66, roy=0.02,   op=13.10, sus=0.33, capex=780.9e6, life=18),
    "Colossus": dict(feed=4.94e6, q=dict(NdPr=2843, Dy=105, Tb=21),     pay=0.75, roy=0.0775, op=16.69, sus=2.13, capex=449.0e6, life=25),
    "Caldeira": dict(feed=6.57e6, q=dict(NdPr=3862, Dy=104.7, Tb=22.6), pay=0.70, roy=0.0,    op=31.86, sus=0.0,  capex=498.4e6, life=23),
}

def crf(n):
    return R / (1.0 - (1.0 + R) ** -n)

def net(p, kDy, kTb, floor=None):
    """Receita líquida (US$/t) com Dy e Tb a k vezes o preço chinês; floor = (FDy, FTb)."""
    pDy, pTb = kDy * P["Dy"], kTb * P["Tb"]
    if floor:
        pDy, pTb = max(pDy, floor[0]), max(pTb, floor[1])
    g = (p["q"]["NdPr"] * 1e3 * P["NdPr"] + p["q"]["Dy"] * 1e3 * pDy + p["q"]["Tb"] * 1e3 * pTb) / p["feed"]
    return g * p["pay"] * (1.0 - p["roy"])

def cf(p, ln, tax=True):
    """Fluxo operacional anual pós-IR por tonelada (antes do CAPEX inicial), convenção da Tabela 6."""
    dep = p["capex"] / p["life"] / p["feed"]
    t = TAX * max(0.0, ln - p["op"] - dep) if tax else 0.0
    return ln - p["op"] - p["sus"] - t

def p_on(t, D, mu=0.0, p0=1.0):
    lam = 0.0 if np.isinf(D) else 1.0 / D
    if lam + mu == 0:
        return p0
    pi = mu / (lam + mu)
    return pi + (p0 - pi) * np.exp(-(lam + mu) * t)

def npv(name, D, scen="A", L=0.0, mu=0.0, tax=True, floor=None, p0=1.0):
    """VPL esperado (US$ M) na data de início da produção (t = L)."""
    p = PRJ[name]
    k = K_ON[scen]
    c_on = cf(p, net(p, k["Dy"], k["Tb"], floor), tax)
    c_off = cf(p, net(p, K_OFF, K_OFF, floor), tax)
    v = -p["capex"]
    for s in range(1, p["life"] + 1):
        pr = p_on(L + s - 0.5, D, mu, p0)
        v += p["feed"] * (pr * c_on + (1.0 - pr) * c_off) / (1.0 + R) ** s
    return v / 1e6

def guar_cost(name, D, F, scen="A", L=0.0, mu=0.0, at_nov26=False):
    """VP esperado (US$ M) dos pagamentos do piso (FDy, FTb).
    Se at_nov26=False: avaliado no início da produção (t = L, eq. 11).
    Se at_nov26=True:  descontado a nov./2026 (t = 0) por (1 + R)**L."""
    p = PRJ[name]
    k = K_ON[scen]
    top_off = net(p, K_OFF, K_OFF, F) - net(p, K_OFF, K_OFF)
    top_on  = net(p, k["Dy"], k["Tb"], F) - net(p, k["Dy"], k["Tb"])
    v = 0.0
    for s in range(1, p["life"] + 1):
        pr = p_on(L + s - 0.5, D, mu)
        v += p["feed"] * (pr * top_on + (1.0 - pr) * top_off) / (1.0 + R) ** s
    if at_nov26:
        v /= (1.0 + R) ** L
    return v / 1e6

if __name__ == "__main__":
    print("=== CHECAGEM CONTRA TABELA 6 ===")
    for n, p in PRJ.items():
        ln = net(p, 1, 1)
        ct = p["op"] + p["sus"] + p["capex"] * crf(p["life"]) / p["feed"]
        mg = cf(p, ln) - p["capex"] * crf(p["life"]) / p["feed"]
        print(f"  {n:8s}: liq={ln:.2f}, c_tot={ct:.2f}, margem_posIR={mg:+.2f}, VPL_revog_imed={npv(n, np.inf, 'A', p0=0.0):+.1f} M")

    print("\n=== TABELA 8 – VPL esperado pós-IR (US$ M, L = 0) ===")
    for n in PRJ:
        for scen in "AB":
            vals = [round(npv(n, D, scen)) for D in (np.inf, 10, 5, 2)] + [round(npv(n, np.inf, scen, p0=0.0))]
            print(f"  {n:8s} {scen}: {vals}")

    print("\n=== DURAÇÃO MÍNIMA D* DE CARINA (anos) ===")
    for scen in "AB":
        for L in (0, 2):
            for mu in (0, 0.1):
                d_star = brentq(lambda D: npv("Carina", D, scen, L, mu), 0.05, 500)
                print(f"  Cenario {scen} | L={L} | mu={mu:.1f} -> D* = {d_star:.1f} anos")

    print("\n=== TABELA 9A – Piso uniforme (cunha A) e custo em t = L vs. nov./2026 ===")
    cap_car = PRJ["Carina"]["capex"] / 1e6
    for D in (10, 5, 2):
        for L in (0, 2):
            kf = brentq(lambda k: npv("Carina", D, "A", L, floor=(k * P["Dy"], k * P["Tb"])), 1.0, 10.0)
            F = (kf * P["Dy"], kf * P["Tb"])
            g_L = guar_cost("Carina", D, F, "A", L, at_nov26=False)
            g_0 = guar_cost("Carina", D, F, "A", L, at_nov26=True)
            print(f"  D={D:2d}, L={L} | kF={kf:.2f}x (Dy={F[0]:.0f}, Tb={F[1]:.0f}) | "
                  f"VP(t=L)={g_L:5.0f} M ({g_L/cap_car*100:3.0f}% CAPEX) | "
                  f"VP(nov/26)={g_0:5.0f} M ({g_0/cap_car*100:3.0f}% CAPEX nominal)")

    print("\n=== TABELA 9B – Pisos Serra Verde (Dy 575 / Tb 2050, L = 0) ===")
    for D in (np.inf, 10, 5, 2, 1e-4):
        print(f"  D={str(D):6s} | VPL={npv('Carina', D, 'A', floor=(575, 2050)):+5.0f} M | "
              f"Custo VP={guar_cost('Carina', D, (575, 2050)):4.0f} M")

    # Gráfico 5
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"font.family": "serif", "font.size": 13})
    Dg = np.linspace(0.5, 30, 120)
    fig, ax = plt.subplots(figsize=(9.6, 4.9), dpi=200)
    for scen, L, cor, ls, lab in [
        ("A", 0, "#1f5fbf", "-",  "Cunha das premissas do FS (Dy 7,7×; Tb 3,6×), produção imediata"),
        ("A", 2, "#1f5fbf", "--", "Cunha das premissas do FS, produção em 2 anos"),
        ("B", 0, "#c2410c", "-",  "Cunha de set./2026 (Dy 12,8×; Tb 5,5×), produção imediata"),
        ("B", 2, "#c2410c", "--", "Cunha de set./2026, produção em 2 anos"),
    ]:
        ax.plot(Dg, [npv("Carina", d, scen, L) for d in Dg], color=cor, ls=ls, lw=2.6, label=lab)
        dstar = brentq(lambda D: npv("Carina", D, scen, L), 0.05, 500)
        ax.plot([dstar], [0], "o", color="white", mec="#333", ms=7, zorder=5)
        ax.text(dstar, 45 if L == 0 else -45, f"{dstar:.1f}".replace(".", ","),
                ha="center", va="bottom" if L == 0 else "top", fontsize=12)
    ax.axhline(0, color="#333", lw=1)
    ax.set_xlim(0, 30)
    ax.set_ylim(-850, 1100)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".").replace("-", "−")))
    ax.set_xlabel("Duração esperada dos controles chineses a partir de nov./2026 (anos)")
    ax.set_ylabel("VPL pós-IR de Carina (US$ milhões)")
    ax.grid(axis="y", color="#ddd")
    [ax.spines[k].set_visible(False) for k in ("top", "right")]
    ax.legend(frameon=False, fontsize=11, loc="lower right")
    fig.tight_layout()
    fig.savefig("grafico5_carina_regime.png")
    print("\nFigura salva: grafico5_carina_regime.png")
