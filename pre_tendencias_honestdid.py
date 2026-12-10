# -*- coding: utf-8 -*-
"""
Robustez a tendências prévias no estudo de evento (Equação 8):
1. Estudo de evento com tendência linear específica por elemento (pré completo 2020-2025 e pré recente 2023-2025)
   com inferência exata por permutação (126 combinações).
2. Gráfico 2: painel (a) com o estudo de evento; painel (b) com os limites de Rambachan e Roth (2023)
   lidos de honestdid_resultados.csv, gerado pelo honestdid_replicacao_final.R (rodar o R antes).

Entrada: Precos_ACREI_painel_final.csv (9 óxidos x 77 meses, mai/2020-set/2026).
Saída:   grafico2_event_study_honestdid.png + Tabela 4, Painel C (linhas de tendência) no console.
"""
import warnings
warnings.filterwarnings("ignore")

from itertools import combinations
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import os

df = pd.read_csv("Precos_ACREI_painel_final.csv", parse_dates=["month"]).set_index("month")
TRATADOS = ["Dy", "Tb", "Sm", "Gd", "Y"]
CONTROLES = ["Nd", "Pr", "La", "Ce"]
ELEMS = TRATADOS + CONTROLES

norm_wide = 100 * (np.log(df[ELEMS]) - np.log(df.loc["2025-03-01", ELEMS]))
q_ref = pd.Period("2025Q1", freq="Q")


def detrend_pre(mat, start_dt):
    out = mat.copy()
    t_num = np.arange(len(mat), dtype=float)
    pre_m = (mat.index >= start_dt) & (mat.index <= "2025-03-01")
    t_mar = t_num[mat.index == "2025-03-01"][0]
    for col in ELEMS:
        slope, _ = np.polyfit(t_num[pre_m], mat.loc[pre_m, col].values, 1)
        out[col] = mat[col].values - slope * (t_num - t_mar)
    return out


def run_event_study(mat, tratados, window=(-8, 6)):
    q_mat = mat.copy()
    q_mat["rel_q"] = q_mat.index.to_period("Q").map(lambda q: (q - q_ref).n)
    qm = q_mat.groupby("rel_q")[ELEMS].mean().loc[window[0]:window[1]]
    qm_0 = qm.sub(qm.loc[0], axis=1)

    long = mat.reset_index().melt(id_vars="month", var_name="elem", value_name="y")
    long["trat"] = long["elem"].isin(tratados).astype(float)
    long["rel_q"] = long["month"].dt.to_period("Q").map(lambda q: (q - q_ref).n)
    pnl = long[long["rel_q"].between(window[0], window[1])].copy()
    lags = sorted([q for q in pnl["rel_q"].unique() if q != 0])
    for q in lags:
        pnl[f"es_{q}"] = pnl["trat"] * (pnl["rel_q"] == q).astype(float)
    es_cols = [f"es_{q}" for q in lags]
    fe_e = pd.get_dummies(pnl["elem"], drop_first=True, dtype=float)
    fe_t = pd.get_dummies(pnl["month"], drop_first=True, dtype=float)
    m = sm.OLS(pnl["y"], sm.add_constant(pd.concat([pnl[es_cols], fe_e, fe_t], axis=1))).fit(
        cov_type="cluster", cov_kwds={"groups": pnl["elem"]}
    )

    all_combs = list(combinations(ELEMS, len(tratados)))
    def perm_p(ser):
        obs = ser[tratados].mean() - ser.drop(tratados).mean()
        dist = np.array([ser[list(c)].mean() - ser.drop(list(c)).mean() for c in all_combs])
        return obs, float(np.mean(dist <= obs)), float(np.mean(np.abs(dist) >= abs(obs)))

    summary = {
        "Media pos (t=+1..+6)": perm_p(qm_0.loc[1:6].mean(axis=0)),
        "Final (t=+5..+6)": perm_p(qm_0.loc[5:6].mean(axis=0)),
        "t=+6 (2026T3)": perm_p(qm_0.loc[6]),
    }
    tab = pd.DataFrame(
        {"coef": [m.params[f"es_{q}"] for q in lags], "ep": [m.bse[f"es_{q}"] for q in lags]},
        index=lags,
    )
    tab.loc[0] = [0.0, 0.0]
    tab = tab.sort_index()
    return tab, summary, m, lags


tab_base, sum_base, m_base, lags = run_event_study(norm_wide, TRATADOS)
tab_dt_full, sum_dt_full, _, _ = run_event_study(detrend_pre(norm_wide, "2020-05-01"), TRATADOS)
tab_dt_2023, sum_dt_2023, _, _ = run_event_study(detrend_pre(norm_wide, "2023-01-01"), TRATADOS)


# Rupturas de M̄ em grade fina (passo 0,01), saída do honestdid_replicacao_final.R
MBAR_STAR = {"pré t=-8..-1": (0.21, 0.18), "pré t=-4..-1": (0.33, 0.37)}   # (NW(3), CR2)

if __name__ == "__main__":
    print("=== Tabela 4, Painel C: estudo de evento, base vs. tendência linear por elemento ===")
    for lbl, s in [("Base (Eq. 8)", sum_base), ("Pré completo (2020-2025)", sum_dt_full), ("Pré recente (2023-2025)", sum_dt_2023)]:
        print(lbl, {k: tuple(round(x, 3) for x in v) for k, v in s.items()})

    plt.rcParams["font.family"] = "serif"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.35), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax1.axhline(0, color="#666", lw=.8, ls="--"); ax1.axvline(.5, color="#B22222", lw=1.1, ls=":")
    ax1.errorbar(tab_base.index, tab_base["coef"], yerr=1.645 * tab_base["ep"], fmt="o-", color="#1B365D", ecolor="#7A96B8",
                 capsize=2.8, lw=1.7, ms=4.5, label="Base (Eq. 8, IC 90%, cluster)", zorder=4)
    ax1.plot(tab_dt_2023.index, tab_dt_2023["coef"], "s--", color="#C05621", lw=1.35, ms=3.8, label="Tend. linear/elem. (2023–2025)")
    ax1.plot(tab_dt_full.index, tab_dt_full["coef"], "^:", color="#2F855A", lw=1.35, ms=4, label="Tend. linear/elem. (2020–2025)")
    ax1.text(.75, 57, "Anúncio nº 18\n(abr./2025)", color="#B22222", fontsize=8.5, va="top")
    ax1.set_title("(a) Estudo de evento e tendências lineares prévias", fontsize=10, fontweight="bold", color="#1B365D")
    ax1.set_xlabel("Trimestres relativos a 2025T1 (base = 0)", fontsize=9)
    ax1.set_ylabel("Diferença em log-preço (pontos log, ×100)", fontsize=9)
    ax1.set_ylim(-68, 70); ax1.grid(axis="y", alpha=.25); ax1.legend(loc="lower left", fontsize=7.8)
    for a in (ax1, ax2):
        a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)

    if not os.path.exists("honestdid_resultados.csv"):
        raise SystemExit("Rode antes honestdid_replicacao_final.R para gerar honestdid_resultados.csv (painel b).")
    hd = pd.read_csv("honestdid_resultados.csv")
    hd = hd[(hd.alvo == "fim (t=+5,+6)") & (hd.restricao != "original") & (hd.restricao.str.startswith("Delta_RM"))]
    ax2.axhline(0, color="#666", lw=.9, ls="--")
    cor = {"pré t=-8..-1": "#C05621", "pré t=-4..-1": "#1B365D"}
    for w, lab in [("pré t=-8..-1", "t = −8..−1"), ("pré t=-4..-1", "t = −4..−1")]:
        d = hd[(hd.variancia == "NW(3)") & (hd.janela == w)].sort_values("parametro")
        ax2.fill_between(d.parametro, d.lb, d.ub, color=cor[w], alpha=.18 if "8" in w else .30, label=f"IC 90% NW(3), pré {lab}")
        ax2.plot(d.parametro, d.ub, "o-", color=cor[w], lw=1.3, ms=2.8); ax2.plot(d.parametro, d.lb, "-", color=cor[w], lw=1.0)
        c = hd[(hd.variancia == "CR2") & (hd.janela == w)].sort_values("parametro")
        ax2.plot(c.parametro, c.ub, "--", color=cor[w], lw=1.0, alpha=.9, label=f"Lim. sup. CR2, pré {lab}")
    for w, xy in [("pré t=-8..-1", (.03, 40)), ("pré t=-4..-1", (.40, -40))]:
        x, x_cr2 = MBAR_STAR[w]
        ax2.axvline(x, color=cor[w], lw=.9, ls=":"); ax2.scatter([x], [0], color=cor[w], s=26, zorder=5)
        ax2.annotate(f"$\\bar M^*$ = {x:.2f}\n(CR2: {x_cr2:.2f})".replace(".", ","), xy=(x, 0), xytext=xy, fontsize=8.3,
                     color=cor[w], arrowprops=dict(arrowstyle="->", color=cor[w], lw=.8))
    ax2.set_title("(b) HonestDiD: $\\Delta^{RM}$ (C-LF), efeito em t = +5, +6", fontsize=10, fontweight="bold", color="#1B365D")
    ax2.set_xlabel("$\\bar{M}$ (múltiplo do maior desvio prévio)", fontsize=9)
    ax2.set_ylabel("IC 90% pós-choque (pontos log, ×100)", fontsize=9)
    ax2.set_xlim(0, .75); ax2.set_ylim(-170, 100); ax2.grid(axis="y", alpha=.25); ax2.legend(loc="lower left", fontsize=7.1)
    plt.tight_layout(); plt.savefig("grafico2_event_study_honestdid.png", dpi=300)
    print("Figura salva: grafico2_event_study_honestdid.png")
