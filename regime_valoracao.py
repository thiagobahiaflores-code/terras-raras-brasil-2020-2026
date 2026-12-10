"""Valor dos projetos sob risco de mudança de regime da cunha (seções 3.4 e 4.5; Tabelas 8 e 9; Gráfico 5).
Parâmetros e convenções idênticos aos da Tabela 2 e da Tabela 6 do artigo v2."""
import numpy as np
from scipy.optimize import brentq

R = 0.08; TAX = 0.34
P = dict(NdPr=109.09, Dy=214.22, Tb=992.96)             # China, set./2026, US$/kg (nota da Tabela 6)
K_OFF = 1.15                                            # cunha pré-controle (1,1-1,2)
K_ON = {'A': dict(Dy=1640 / 214.22, Tb=3609 / 992.96),  # premissas Argus do FS de Carina
        'B': dict(Dy=2750 / 214.22, Tb=5500 / 992.96)}  # cotações externas de fim de set./2026 (Quadro 2)

PRJ = {
 'Carina':   dict(feed=9.70e6, q=dict(NdPr=1191, Dy=156, Tb=27), pay=.66, roy=.02, op=13.10, sus=0.33, capex=780.9e6, life=18),
 'Colossus': dict(feed=4.94e6, q=dict(NdPr=2843, Dy=105, Tb=21), pay=.75, roy=.0775, op=16.69, sus=2.13, capex=449.0e6, life=25),
 'Caldeira': dict(feed=6.57e6, q=dict(NdPr=3862, Dy=104.7, Tb=22.6), pay=.70, roy=0.0, op=31.86, sus=0.0, capex=498.4e6, life=23)}

def crf(n): return R / (1 - (1 + R) ** -n)

def net(p, kDy, kTb, floor=None):
    """receita líquida US$/t com Dy e Tb a k vezes o preço chinês; floor = (FDy,FTb) piso de preço."""
    pDy, pTb = kDy * P['Dy'], kTb * P['Tb']
    if floor: pDy, pTb = max(pDy, floor[0]), max(pTb, floor[1])
    g = (p['q']['NdPr'] * 1e3 * P['NdPr'] + p['q']['Dy'] * 1e3 * pDy + p['q']['Tb'] * 1e3 * pTb) / p['feed']
    return g * p['pay'] * (1 - p['roy'])

def cf(p, ln, tax=True):
    """fluxo operacional anual por tonelada (antes do capital inicial), convenção da Tabela 6"""
    dep = p['capex'] / p['life'] / p['feed']
    t = TAX * max(0.0, ln - p['op'] - dep) if tax else 0.0
    return ln - p['op'] - p['sus'] - t

def p_on(t, D, mu=0.0, p0=1.0):
    lam = 0.0 if np.isinf(D) else 1.0 / D
    if lam + mu == 0: return p0
    pi = mu / (lam + mu)
    return pi + (p0 - pi) * np.exp(-(lam + mu) * t)

def npv(name, D, scen='A', L=0.0, mu=0.0, tax=True, floor=None, p0=1.0):
    """VPL (US$ M) na data de início da produção; o regime evolui desde nov./2026, a produção começa em L anos."""
    p = PRJ[name]; k = K_ON[scen]
    c_on = cf(p, net(p, k['Dy'], k['Tb'], floor), tax); c_off = cf(p, net(p, K_OFF, K_OFF, floor), tax)
    v = -p['capex']
    for s in range(1, p['life'] + 1):
        pr = p_on(L + s - 0.5, D, mu, p0)
        v += p['feed'] * (pr * c_on + (1 - pr) * c_off) / (1 + R) ** s
    return v / 1e6

def guar_cost(name, D, F, scen='A', L=0.0, mu=0.0):
    """VP esperado (US$ M) dos pagamentos de um piso de preço (FDy,FTb) para Dy e Tb, pago na receita líquida"""
    p = PRJ[name]; v = 0.0
    top = net(p, K_OFF, K_OFF, F) - net(p, K_OFF, K_OFF)           # só paga no regime sem controles
    k = K_ON[scen]; top_on = net(p, k['Dy'], k['Tb'], F) - net(p, k['Dy'], k['Tb'])
    for s in range(1, p['life'] + 1):
        pr = p_on(L + s - 0.5, D, mu)
        v += p['feed'] * (pr * top_on + (1 - pr) * top) / (1 + R) ** s
    return v / 1e6

if __name__ == '__main__':
    # checagens contra a Tabela 6 (L=0, regime permanente = margem estática)
    for n, p in PRJ.items():
        ln = net(p, 1, 1); ct = p['op'] + p['sus'] + p['capex'] * crf(p['life']) / p['feed']
        print(n, 'líquida China', round(ln, 2), 'custo total', round(ct, 2), 'margem pós-IR', round(cf(p, ln) - p['capex'] * crf(p['life']) / p['feed'], 2),
              'VPL China permanente', round(npv(n, np.inf, 'A', p0=0.0), 1))
    print('kmin pós-IR Carina (VPL=0, regime fixo):', round(brentq(lambda k: npv('Carina', np.inf, p0=1.0) if False else
          (lambda kk: (cf(PRJ['Carina'], net(PRJ['Carina'], kk, kk)) - PRJ['Carina']['capex'] * crf(18) / PRJ['Carina']['feed']))(k), 1, 10), 2))
    print()
    rows = []
    for n in PRJ:
        for scen in 'AB':
            r = [npv(n, D, scen) for D in (np.inf, 10, 5, 2)] + [npv(n, np.inf, scen, p0=0.0)]
            print(n, scen, [round(x) for x in r])
    print()
    for scen in 'AB':
        for L in (0, 2):
            for mu in (0, 0.1):
                try: d = brentq(lambda D: npv('Carina', D, scen, L, mu), 0.05, 500)
                except ValueError: d = float('nan')
                print('D* Carina', scen, 'L', L, 'mu', mu, round(d, 1))
    print()
    # piso uniforme k*P (Dy,Tb) que zera o VPL de Carina, e custo esperado do piso
    for D in (2, 5, 10):
        for L in (0, 2):
            f = lambda kf: npv('Carina', D, 'A', L, floor=(kf * P['Dy'], kf * P['Tb']))
            try: kf = brentq(f, 1.0, 10)
            except ValueError: kf = float('nan')
            F = (kf * P['Dy'], kf * P['Tb'])
            print('D', D, 'L', L, 'piso', round(kf, 2), 'FDy', round(F[0]), 'FTb', round(F[1]), 'custo VP', round(guar_cost('Carina', D, F, 'A', L)))
    # pisos Serra Verde (575 / 2050) em Carina, NdPr a 109,09
    for D in (np.inf, 10, 5, 2, 0.0001):
        print('SV floor D', D, 'VPL', round(npv('Carina', D, 'A', floor=(575, 2050))), 'custo', round(guar_cost('Carina', D, (575, 2050))))

    # Gráfico 5: VPL esperado pós-IR de Carina em função da duração esperada dos controles
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"font.family": "serif", "font.size": 13})
    Dg = np.linspace(0.5, 30, 120)
    fig, ax = plt.subplots(figsize=(9.6, 4.9), dpi=200)
    for scen, L, cor, ls, lab in [("A", 0, "#1f5fbf", "-", "Cunha das premissas do FS (Dy 7,7×; Tb 3,6×), produção imediata"),
                                  ("A", 2, "#1f5fbf", "--", "Cunha das premissas do FS, produção em 2 anos"),
                                  ("B", 0, "#c2410c", "-", "Cunha de set./2026 (Dy 12,8×; Tb 5,5×), produção imediata"),
                                  ("B", 2, "#c2410c", "--", "Cunha de set./2026, produção em 2 anos")]:
        ax.plot(Dg, [npv("Carina", d, scen, L) for d in Dg], color=cor, ls=ls, lw=2.6, label=lab)
        dstar = brentq(lambda D: npv("Carina", D, scen, L), 0.05, 500)
        ax.plot([dstar], [0], "o", color="white", mec="#333", ms=7, zorder=5)
        ax.text(dstar, 45 if L == 0 else -45, f"{dstar:.1f}".replace(".", ","), ha="center", va="bottom" if L == 0 else "top", fontsize=12)
    ax.axhline(0, color="#333", lw=1); ax.set_xlim(0, 30); ax.set_ylim(-850, 1100)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".").replace("-", "−")))
    ax.set_xlabel("Duração esperada dos controles chineses a partir de nov./2026 (anos)")
    ax.set_ylabel("VPL pós-IR de Carina (US$ milhões)")
    ax.grid(axis="y", color="#ddd"); [ax.spines[k].set_visible(False) for k in ("top", "right")]
    ax.legend(frameon=False, fontsize=11, loc="lower right"); fig.tight_layout(); fig.savefig("grafico5_carina_regime.png")
    print("Figura salva: grafico5_carina_regime.png")
