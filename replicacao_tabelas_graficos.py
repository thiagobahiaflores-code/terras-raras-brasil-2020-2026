# -*- coding: utf-8 -*-
"""
Replicação das Tabelas 1, 3, 4 (Painéis A e B), 5, 6 e 7 e dos Gráficos 1, 3 e 4
Artigo: Controles chineses de exportação, cunha de preços e viabilidade das
        terras raras brasileiras (2020–2026) — Versão v7

Entradas:
  - Precos_ACREI_transcricao_conferida.csv (5 séries ACREI: Pr, Nd, Tb, Dy, NdPr; 77 meses)
  - Precos_ACREI_painel_final.csv          (9 óxidos individuais ACREI; 77 meses)
  - Dados_Terras_Raras_Atuais.xlsx         (aba 'Controles': taxa CNY/USD do FRED)

Saídas:
  - Tabelas impressas no console e salvas em CSV (tab1..tab7)
  - grafico1_precos_acrei.png
  - grafico3_cestas.png
  - grafico4_carina_cunha.png
"""
import warnings
warnings.filterwarnings("ignore")

from itertools import combinations
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ------------------------------------------------------------------ 1. Dados ----
p5 = pd.read_csv("Precos_ACREI_transcricao_conferida.csv", parse_dates=["month"]).set_index("month")
p9 = pd.read_csv("Precos_ACREI_painel_final.csv", parse_dates=["month"]).set_index("month")

ctrl = pd.read_excel("Dados_Terras_Raras_Atuais.xlsx", sheet_name="Controles", header=None, skiprows=6)
ctrl.columns = ["month", "GPR", "TPU", "PMETA", "FX"]
ctrl["month"] = pd.to_datetime(ctrl["month"]).dt.to_period("M").dt.to_timestamp()
fx = ctrl.set_index("month")["FX"].astype(float)

d = p5.join(fx, how="left")
d.columns = ["Pr", "Nd", "Tb", "Dy", "NdPr", "FX"]
assert d["FX"].isna().sum() == 0, "Faltam taxas de câmbio na janela mai./2020–set./2026."
usd = d[["NdPr", "Dy", "Tb"]].div(d["FX"], axis=0)

TRATADOS  = ["Dy", "Tb", "Sm", "Gd", "Y"]
CONTROLES = ["Nd", "Pr", "La", "Ce"]
ELEMS     = TRATADOS + CONTROLES
A, B      = "2025-03-01", "2026-09-01"
PISO_SV   = {"NdPr": 110.0, "Dy": 575.0, "Tb": 2050.0}
ARGUS_FS  = {"NdPr": 157.0, "Dy": 1640.0, "Tb": 3609.0}
TAXA      = 0.08
IR_ALIQ   = 0.34
crf       = lambda n, r=TAXA: r / (1.0 - (1.0 + r) ** -n)

# ----------------------------------------------------------------- Tabela 1 ----
all_t1 = p9[ELEMS].join(p5[["NDPR_OX"]].rename(columns={"NDPR_OX": "NdPr"}))
ret_t1 = 100.0 * np.log(all_t1).diff().dropna()

tab1 = pd.DataFrame([
    {
        "Oxido": col,
        "Grupo": "Ref. cestas" if col == "NdPr" else ("Tratado" if col in TRATADOS else "Controle"),
        "Min": all_t1[col].min(),
        "Mediana": all_t1[col].median(),
        "Max": all_t1[col].max(),
        "Var_%_mar25_set26": 100.0 * (all_t1[col].loc[B] / all_t1[col].loc[A] - 1.0),
        "DP_pre": ret_t1.loc[ret_t1.index < "2025-04-01", col].std(),
        "DP_pos": ret_t1.loc[ret_t1.index >= "2025-04-01", col].std(),
    }
    for col in ELEMS + ["NdPr"]
]).set_index("Oxido")

print("=== TABELA 1 – Estatísticas descritivas (CNY/kg) ===")
print(tab1.round(2).to_string())

# ----------------------------------------------------------------- Tabela 3 ----
ret5 = 100.0 * np.log(d[["Pr", "Nd", "Tb", "Dy", "NdPr"]]).diff().dropna()
Dt = (ret5.index >= "2025-04-01").astype(float)
Pt = (ret5.index == "2025-04-01").astype(float)
St = (ret5.index >= "2025-05-01").astype(float)
pre5 = ret5.loc[ret5.index < "2025-04-01"]
pos5 = ret5.loc[ret5.index >= "2025-04-01"]

tab3_rows = {}
for elem in ["Dy", "Tb"]:
    X = pd.DataFrame({"const": 1.0, "r_ndpr": ret5["NdPr"], "inter": ret5["NdPr"] * Dt, "pulso": Pt, "degrau": St}, index=ret5.index)
    m = sm.OLS(ret5[elem], X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    L = np.array([0.0, 1.0, 1.0, 0.0, 0.0])
    b_pos = float(L @ m.params.values)
    se_pos = float(np.sqrt(L @ m.cov_params().values @ L))

    roll_b = np.array([
        sm.OLS(pre5[elem].iloc[i:i + 18], sm.add_constant(pre5["NdPr"].iloc[i:i + 18])).fit().params["NdPr"]
        for i in range(len(pre5) - 18 + 1)
    ])
    m_pre = sm.OLS(pre5[elem], sm.add_constant(pre5["NdPr"])).fit()
    ar_18 = float(pos5[elem].sum() - m_pre.predict(sm.add_constant(pos5["NdPr"])).sum())

    # Placebos leave-window-out (41 janelas de 18 meses no pré-choque)
    plac_ar = []
    for i in range(len(pre5) - 18 + 1):
        idx_w = np.arange(i, i + 18)
        idx_tr = np.setdiff1d(np.arange(len(pre5)), idx_w)
        mtr = sm.OLS(pre5[elem].iloc[idx_tr], sm.add_constant(pre5["NdPr"].iloc[idx_tr])).fit()
        plac_ar.append(float(pre5[elem].iloc[idx_w].sum() - mtr.predict(sm.add_constant(pre5["NdPr"].iloc[idx_w])).sum()))
    plac_ar = np.array(plac_ar)

    tab3_rows[elem] = {
        "beta_pre": f"{m.params['r_ndpr']:.2f} ({m.bse['r_ndpr']:.2f})",
        "delta": f"{m.params['inter']:.2f} ({m.bse['inter']:.2f})",
        "p_delta": f"{m.pvalues['inter']:.4f}",
        "beta_pos": f"{b_pos:.2f} ({se_pos:.2f})",
        "R2": f"{m.rsquared:.2f}",
        "roll_min_max": f"{roll_b.min():.2f} e {roll_b.max():.2f}",
        "roll_le": f"{int((roll_b <= b_pos).sum())} de {len(roll_b)}",
        "AR_18m": f"{ar_18:.1f}",
        "placebos_le": f"{int((plac_ar <= ar_18).sum())} de {len(plac_ar)}",
    }

print("\n=== TABELA 3 – Desacoplamento de Dy e Tb em relação ao NdPr (Eq. 6) ===")
print(pd.DataFrame(tab3_rows).to_string())

# ------------------------------------------------------- Tabela 4 (Painéis A e B) ----
ret9 = 100.0 * np.log(p9[ELEMS]).diff().dropna()

def para_painel(mat, tratados):
    long = mat.reset_index().melt(id_vars="month", var_name="elem", value_name="y")
    long["trat"] = long["elem"].isin(tratados).astype(float)
    long["post"] = (long["month"] >= "2025-04-01").astype(float)
    long["did"] = long["trat"] * long["post"]
    long["abs_y"] = long["y"].abs()
    return long

def twfe_ols(panel, y_col="y"):
    fe_e = pd.get_dummies(panel["elem"], drop_first=True, dtype=float)
    fe_t = pd.get_dummies(panel["month"], drop_first=True, dtype=float)
    X = sm.add_constant(pd.concat([panel[["did"]], fe_e, fe_t], axis=1))
    return sm.OLS(panel[y_col], X).fit(cov_type="cluster", cov_kwds={"groups": panel["elem"]})

def did_permutacao(mat, tratados, y_abs=False):
    M = mat.abs() if y_abs else mat
    post_m = M.index >= "2025-04-01"
    diff_i = M.loc[post_m].mean() - M.loc[~post_m].mean()
    theta = float(diff_i[tratados].mean() - diff_i.drop(tratados).mean())
    dist = np.array([
        float(diff_i[list(c)].mean() - diff_i.drop(list(c)).mean())
        for c in combinations(M.columns, len(tratados))
    ])
    return dict(
        theta_mensal=theta,
        acum_18m=18.0 * theta if not y_abs else np.nan,
        pct_18m=(np.exp(18.0 * theta / 100.0) - 1.0) * 100.0 if not y_abs else np.nan,
        n_comb=len(dist),
        p_perm_unilat=float(np.mean(dist <= theta)),
        p_perm_bilat=float(np.mean(np.abs(dist) >= abs(theta))),
    )

especs_a = [
    ("Painel completo (5 trat vs. 4 ctrl)", TRATADOS, CONTROLES),
    ("4 tratados sem Y (Dy, Tb, Sm, Gd vs. 4 ctrl)", ["Dy", "Tb", "Sm", "Gd"], CONTROLES),
    ("Apenas Nd e Pr como controle (5 vs. 2)", TRATADOS, ["Nd", "Pr"]),
    ("Apenas La e Ce como controle (5 vs. 2)", TRATADOS, ["La", "Ce"]),
    ("Apenas Dy e Tb vs. todos controles (2 vs. 4)", ["Dy", "Tb"], CONTROLES),
]
res_t4a = []
for nome, tl, cl in especs_a:
    sub = ret9[tl + cl]
    m = twfe_ols(para_painel(sub, tl), y_col="y")
    res_t4a.append({"Especificacao": nome, "ep_cluster": m.bse["did"], **did_permutacao(sub, tl, y_abs=False)})

res_t4b = []
for nome, tl in [("Painel completo (5 trat vs. 4 ctrl)", TRATADOS), ("4 tratados sem Y", ["Dy", "Tb", "Sm", "Gd"])]:
    sub = ret9[tl + CONTROLES]
    m = twfe_ols(para_painel(sub, tl), y_col="abs_y")
    res_t4b.append({"Especificacao": nome, "ep_cluster": m.bse["did"], **did_permutacao(sub, tl, y_abs=True)})

print("\n=== TABELA 4, PAINEL A – DiD retornos mensais (Eq. 7) ===")
print(pd.DataFrame(res_t4a).set_index("Especificacao")[["theta_mensal", "ep_cluster", "acum_18m", "pct_18m", "n_comb", "p_perm_unilat", "p_perm_bilat"]].round(3).to_string())
print("\n=== TABELA 4, PAINEL B – DiD volatilidade |r_it| ===")
print(pd.DataFrame(res_t4b).set_index("Especificacao")[["theta_mensal", "ep_cluster", "n_comb", "p_perm_unilat", "p_perm_bilat"]].round(3).to_string())

# ----------------------------------------------------------------- Tabela 5 ----
depositos = {
    "Carina (GO)":   dict(treo=1572.0,  NdPr=293.0,  Dy=43.0, Tb=6.8),
    "Colossus (MG)": dict(treo=2505.0,  NdPr=562.0,  Dy=26.0, Tb=5.0),
    "Caldeira (MG)": dict(treo=2317.0,  NdPr=492.0,  Dy=21.0, Tb=4.0),
    "Araxá (MG)":    dict(treo=41300.0, NdPr=7800.0, Dy=0.0,  Tb=0.0),
}
cesta_fn = lambda dep, P: (dep["NdPr"] * P["NdPr"] + dep["Dy"] * P["Dy"] + dep["Tb"] * P["Tb"]) / dep["treo"]

tab5 = pd.DataFrame([
    {
        "Deposito": nm,
        "Teor_%": dep["treo"] / 10000.0,
        "China_mar25": cesta_fn(dep, usd.loc[A]),
        "China_set26": cesta_fn(dep, usd.loc[B]),
        "SerraVerde": cesta_fn(dep, PISO_SV),
        "ExChina": cesta_fn(dep, ARGUS_FS),
        "Razao_Ext_China": cesta_fn(dep, ARGUS_FS) / cesta_fn(dep, usd.loc[B]),
        "Minerio_China_t": cesta_fn(dep, usd.loc[B]) * dep["treo"] / 1000.0,
        "Minerio_ExChina_t": cesta_fn(dep, ARGUS_FS) * dep["treo"] / 1000.0,
    }
    for nm, dep in depositos.items()
]).set_index("Deposito")

print("\n=== TABELA 5 – Valor das cestas (US$/kg TREO) e minério in situ (US$/t) ===")
print(tab5.round(2).to_string())

# ----------------------------------------------------------- Tabelas 6 e 7 ----
anos_cal = 88829.0 / 3862.0
f_col = 123.5e6 / 25.0
f_cal = 151.071e6 / anos_cal
reo_col = 4446e3

projetos = {
    "Carina": dict(
        feed=9.7e6, anos=18.0,
        prod={"NdPr": 1191e3, "Dy": 156e3, "Tb": 27e3},
        pay=0.66, roy=0.02, opex=13.10, capex=780.9e6,
        sust_t=56.7e6 / 170.8e6, taxa_fixa_t=0.0,
    ),
    "Colossus": dict(
        feed=f_col, anos=25.0,
        prod={
            "NdPr": reo_col * (62.38 / 129.0 + 20.26 / 130.0),
            "Dy": reo_col * (5.92 / 251.0),
            "Tb": reo_col * (5.31 / 1128.0),
        },
        pay=0.75, roy=0.0775, opex=80.9e6 / f_col, capex=449.0e6,
        sust_t=10.5e6 / f_col, taxa_fixa_t=1.74 / 5.55,
    ),
    "Caldeira": dict(
        feed=f_cal, anos=anos_cal,
        prod={"NdPr": 3862e3, "Dy": 2408e3 / anos_cal, "Tb": 519e3 / anos_cal},
        pay=0.70, roy=0.0, opex=16.74 * 12500e3 / f_cal, capex=498.4e6,
        sust_t=0.0, taxa_fixa_t=0.0,
    ),
}

def avaliar(cfg, P, sep_fixa_kg=None, ir=IR_ALIQ, credito_outros=0.0):
    q = {k: v / cfg["feed"] for k, v in cfg["prod"].items()}
    q_mreo = sum(q.values())
    bruta = sum(q[k] * P[k] for k in q) + credito_outros
    rec_sep = bruta * cfg["pay"] if sep_fixa_kg is None else max(0.0, bruta - q_mreo * sep_fixa_kg)
    liquida = rec_sep * (1.0 - cfg["roy"])
    custo_op = cfg["opex"] + cfg["taxa_fixa_t"]
    custo_tot = custo_op + (cfg["capex"] * crf(cfg["anos"])) / cfg["feed"] + cfg["sust_t"]
    dep_t = (cfg["capex"] / cfg["anos"]) / cfg["feed"]
    imposto = ir * max(0.0, liquida - custo_op - dep_t)
    return {
        "Bruta": bruta, "Liquida": liquida, "Custo_Op": custo_op, "Custo_Tot": custo_tot,
        "Margem_PreIR": liquida - custo_tot, "IR_34%": imposto, "Margem_PosIR": (liquida - custo_tot) - imposto,
    }

cenarios = {"China mar./2025": usd.loc[A], "China set./2026": usd.loc[B], "Pisos Serra Verde": PISO_SV, "Ex-China (Argus/FS)": ARGUS_FS}
tab6 = pd.DataFrame([
    {"Projeto": prj, "Cenario": cen, **avaliar(cfg, P)}
    for prj, cfg in projetos.items() for cen, P in cenarios.items()
]).set_index(["Projeto", "Cenario"])

print("\n=== TABELA 6 – Netback comparativo pré e pós-IR 34% (US$/t) ===")
print(tab6.round(2).to_string())

P_s26 = usd.loc[B]

def kmin_carina(P_base, pos_ir=False, sep_fixa_kg=None, share_outros=0.0):
    cfg = projetos["Carina"]
    q = {k: v / cfg["feed"] for k, v in cfg["prod"].items()}
    q_mreo = sum(q.values())
    c_op = cfg["opex"]
    c_tot = c_op + (cfg["capex"] * crf(cfg["anos"])) / cfg["feed"] + cfg["sust_t"]
    dep_t = (cfg["capex"] / cfg["anos"]) / cfg["feed"]
    R_req = c_tot if not pos_ir else (c_tot - IR_ALIQ * (c_op + dep_t)) / (1.0 - IR_ALIQ)
    rec_sep = R_req / (1.0 - cfg["roy"])
    bruta_tot = rec_sep / cfg["pay"] if sep_fixa_kg is None else rec_sep + q_mreo * sep_fixa_kg
    bruta_mreo = bruta_tot * (1.0 - share_outros)
    return (bruta_mreo - q["NdPr"] * P_base["NdPr"]) / (q["Dy"] * P_base["Dy"] + q["Tb"] * P_base["Tb"])

tab7a = pd.DataFrame([
    {"Especificacao": "Base (Pré-IR, só MREO)", "k_min": kmin_carina(P_s26, False)},
    {"Especificacao": "Pós-IR 34% (só MREO)", "k_min": kmin_carina(P_s26, True)},
    {"Especificacao": "Sep. fixa US$ 25/kg MREO (Pós-IR)", "k_min": kmin_carina(P_s26, True, sep_fixa_kg=25.0)},
    {"Especificacao": "Outros óxidos/Y +20% bruta (Pós-IR)", "k_min": kmin_carina(P_s26, True, share_outros=0.20)},
    {"Especificacao": "Outros óxidos/Y +41% bruta FS (Pós-IR)", "k_min": kmin_carina(P_s26, True, share_outros=0.41)},
]).set_index("Especificacao")

tab7b = pd.DataFrame([
    {"Projeto": prj,
     "Proporc_DFS": avaliar(cfg, P_s26)["Margem_PosIR"],
     "Fixa_20": avaliar(cfg, P_s26, sep_fixa_kg=20.0)["Margem_PosIR"],
     "Fixa_35": avaliar(cfg, P_s26, sep_fixa_kg=35.0)["Margem_PosIR"]}
    for prj, cfg in projetos.items()
]).set_index("Projeto")

q_y_col = (reo_col * (4.35 / 31.0)) / f_col
tab7c = pd.DataFrame([
    {"Preco_Y": py, "Cred_Bruto_t": q_y_col * py,
     "Liquida": avaliar(projetos["Colossus"], P_s26, credito_outros=q_y_col * py)["Liquida"],
     "Margem_PosIR": avaliar(projetos["Colossus"], P_s26, credito_outros=q_y_col * py)["Margem_PosIR"]}
    for py in [0.0, 7.0, 31.0, 100.0]
]).set_index("Preco_Y")

print("\n=== TABELA 7 – Sensibilidades (set./2026) ===")
print(tab7a.round(2).to_string())
print(tab7b.round(2).to_string())
print(tab7c.round(2).to_string())

# ------------------------------------------------------- Gráficos 1, 3 e 4 ----
plt.rcParams.update({"font.family": "serif", "font.size": 11})

# Gráfico 1: Índices de preços chineses (mar./2025 = 100)
idx_p = 100.0 * d[["NdPr", "Dy", "Tb"]].div(d.loc[A, ["NdPr", "Dy", "Tb"]])
fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
ax.plot(idx_p.index, idx_p["NdPr"], color="#1f5fbf", lw=2.4)
ax.plot(idx_p.index, idx_p["Tb"],   color="#888888", lw=1.8, ls="--")
ax.plot(idx_p.index, idx_p["Dy"],   color="#333333", lw=1.8)
ax.axvline(pd.Timestamp("2025-04-01"), color="#111111", lw=1.1, ls="--")
ax.text(pd.Timestamp("2025-03-01"), 242, "Anúncio nº 18\n(abr./2025)", ha="right", va="top", fontsize=10.5)
last_dt = idx_p.index[-1] + pd.Timedelta(days=25)
ax.text(last_dt, idx_p["NdPr"].iloc[-1], f"NdPr {idx_p['NdPr'].iloc[-1]:.0f}", color="#1f5fbf", va="center", fontsize=11)
ax.text(last_dt, idx_p["Tb"].iloc[-1],   f"Tb {idx_p['Tb'].iloc[-1]:.0f}",     color="#777777", va="center", fontsize=11)
ax.text(last_dt, idx_p["Dy"].iloc[-1],   f"Dy {idx_p['Dy'].iloc[-1]:.0f}",     color="#333333", va="center", fontsize=11)
ax.set_ylabel("Índice (mar./2025 = 100)")
ax.set_ylim(0, 250)
ax.set_xlim(idx_p.index[0], pd.Timestamp("2026-10-15"))
ax.grid(axis="y", color="#dddddd")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout(); plt.savefig("grafico1_precos_acrei.png", dpi=200); plt.close()

# Gráfico 3: Valor mensal das cestas a preços chineses (US$/kg de TREO)
cestas_ts = pd.DataFrame({
    nm.split(" ")[0]: (dep["NdPr"] * usd["NdPr"] + dep["Dy"] * usd["Dy"] + dep["Tb"] * usd["Tb"]) / dep["treo"]
    for nm, dep in depositos.items()
})
fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
estilos = [("Carina", "#1f5fbf", "-", 2.5), ("Colossus", "#444444", "-", 1.9),
           ("Caldeira", "#888888", "--", 1.8), ("Araxá", "#b0b0b0", ":", 1.9)]
for col, cor, ls, lw in estilos:
    ax.plot(cestas_ts.index, cestas_ts[col], color=cor, ls=ls, lw=lw)
ax.axvline(pd.Timestamp("2025-04-01"), color="#111111", lw=1.1, ls="--")
ax.text(pd.Timestamp("2025-03-01"), 58, "Anúncio nº 18\n(abr./2025)", ha="right", va="top", fontsize=10.5)
offsets = {"Carina": 0.4, "Colossus": -0.9, "Caldeira": -2.5, "Araxá": -0.4}
for col, cor, _, _ in estilos:
    v_f = cestas_ts[col].iloc[-1]
    ax.text(last_dt, v_f + offsets[col], f"{col} {v_f:.1f}".replace(".", ","), color=cor, va="center", fontsize=10.5)
ax.set_ylabel("US$ por kg de TREO")
ax.set_ylim(0, 60)
ax.set_xlim(cestas_ts.index[0], pd.Timestamp("2026-10-15"))
ax.grid(axis="y", color="#dddddd")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout(); plt.savefig("grafico3_cestas.png", dpi=200); plt.close()

# Gráfico 4: Receita líquida de Carina em função da cunha de Dy e Tb (set./2026)
cfg_c = projetos["Carina"]
qc = {k: v / cfg_c["feed"] for k, v in cfg_c["prod"].items()}
fator_c = cfg_c["pay"] * (1.0 - cfg_c["roy"])
c_tot_c = cfg_c["opex"] + (cfg_c["capex"] * crf(cfg_c["anos"])) / cfg_c["feed"] + cfg_c["sust_t"]
k_grid = np.linspace(1.0, 11.0, 200)
rec_k = fator_c * (qc["NdPr"] * P_s26["NdPr"] + k_grid * (qc["Dy"] * P_s26["Dy"] + qc["Tb"] * P_s26["Tb"]))

# Cunhas ponderadas pela receita de Dy e Tb de Carina nos 4 marcos do Quadro 2
w_dy = (qc["Dy"] * P_s26["Dy"]) / (qc["Dy"] * P_s26["Dy"] + qc["Tb"] * P_s26["Tb"])
w_tb = 1.0 - w_dy
marcos = [
    ("Cunha de abr./2025\n(antes dos controles)", w_dy * 1.2 + w_tb * 1.1, (0.15, -5.0)),
    ("Cunha de maio/2025",  w_dy * 3.8 + w_tb * 3.0, (0.20, -4.0)),
    ("Cunha de abr./2026",  w_dy * 5.5 + w_tb * 4.5, (-0.10, 3.2)),
    ("Cunha de set./2026",  w_dy * 12.85 + w_tb * 5.5, (-0.15, 2.8)),
]
fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
ax.plot(k_grid, rec_k, color="#1f5fbf", lw=2.5)
ax.axhline(cfg_c["opex"], color="#444444", lw=1.1, ls="--")
ax.axhline(c_tot_c, color="#444444", lw=1.1, ls="--")
ax.text(10.95, cfg_c["opex"] + 1.0, f"Custo operacional: US$ {cfg_c['opex']:.1f}/t".replace(".", ","), ha="right", color="#444444", fontsize=10)
ax.text(10.95, c_tot_c + 1.0, f"Custo total: US$ {c_tot_c:.1f}/t".replace(".", ","), ha="right", color="#444444", fontsize=10)
for lbl, km, (dx, dy) in marcos:
    rk = fator_c * (qc["NdPr"] * P_s26["NdPr"] + km * (qc["Dy"] * P_s26["Dy"] + qc["Tb"] * P_s26["Tb"]))
    ax.plot([km], [rk], "o", color="#1f5fbf", mec="white", mew=1.5, ms=7, zorder=5)
    ha = "right" if dx < 0 else "left"
    ax.text(km + dx, rk + dy, lbl, ha=ha, va="center", fontsize=9.8)
ax.set_xlim(1, 11); ax.set_ylim(0, 60); ax.set_xticks(range(1, 12))
ax.set_xlabel("Cunha: preço de Dy e Tb fora da China em múltiplos do preço chinês")
ax.set_ylabel("Receita líquida (US$/t), preços de set./2026")
ax.grid(axis="y", color="#dddddd")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout(); plt.savefig("grafico4_carina_cunha.png", dpi=200); plt.close()

print("\nGráficos salvos: grafico1_precos_acrei.png, grafico3_cestas.png e grafico4_carina_cunha.png")
