# =============================================================================
# Replicação oficial — Limites de Rambachan e Roth (2023) no pacote HonestDiD
# Artigo: Controles chineses de exportação, cunha de preços e viabilidade das
#         terras raras brasileiras (2020–2026) — Versão v7
#         (Tabela 4, Painel C; Gráfico 2b; Seção 4.1)
#
# O que este script reproduz integralmente:
#   1. Estudo de evento trimestral da Eq. (8) com matrizes de variância:
#      - Panel Newey-West NW(3) (posto completo 14, sem regularização);
#      - CR2 de Bell-McCaffrey / Pustejovsky-Tipton (encolhimento diagonal de 5%
#        para contornar o posto máximo 7 com 9 clusters).
#   2. Δ^RM (método C-LF no HonestDiD):
#      - Grade ampla para curvas do Gráfico 2(b) (Mbar = 0,10 a 1,25);
#      - Grade fina (passo 0,01) em torno do cruzamento de zero para os quatro
#        valores exatos de ruptura M̄* reportados na Tabela 4 e Seção 4.1:
#        NW(3): 0,33 (pré -4..-1) e 0,21 (pré -8..-1);
#        CR2:   0,37 (pré -4..-1) e 0,18 (pré -8..-1).
#   3. Δ^SD (método FLCI no HonestDiD, sem gridPoints):
#      - M = 0, 1, 2 para ambas as janelas prévias sob NW(3):
#        pré -4..-1 (M = 0): [-46,2; +8,5] (ponto -18,8);
#        pré -8..-1 (M = 0): [-48,2; -4,8] (ponto -26,5).
#
# Entrada: Precos_ACREI_painel_final.csv
# Saídas:  honestdid_resultados.csv, honestdid_rupturas_finas.csv,
#          honestdid_flci_sd.csv e honestdid_rm.png
# =============================================================================

# Instalação única (descomente se necessário):
# install.packages(c("data.table", "fixest", "clubSandwich", "ggplot2", "remotes"))
# remotes::install_github("asheshrambachan/HonestDiD")

suppressPackageStartupMessages({
  library(data.table)
  library(fixest)
  library(clubSandwich)
  library(HonestDiD)
  library(ggplot2)
})

set.seed(20261128)
TRATADOS  <- c("Dy", "Tb", "Sm", "Gd", "Y")
CONTROLES <- c("Nd", "Pr", "La", "Ce")
ELEMS     <- c(TRATADOS, CONTROLES)
ALPHA     <- 0.10

# ------------------------------------------------------------------ 1. Dados ----
df <- fread("Precos_ACREI_painel_final.csv")
df[, month := as.IDate(month)]
setorder(df, month)
ref <- df[month == as.IDate("2025-03-01")]
stopifnot(nrow(ref) == 1L)

long <- melt(
  df, id.vars = "month", measure.vars = ELEMS,
  variable.name = "elem", value.name = "p"
)
long[, elem := as.character(elem)]
long[, y := 100 * (log(p) - log(ref[[elem[1]]])), by = elem]
long[, trat := as.integer(elem %in% TRATADOS)]
long[, t_id := (year(month) - 2020L) * 12L + month(month)]
long[, rel_q := (year(month) - 2025L) * 4L + (quarter(month) - 1L)]

pnl <- long[rel_q >= -8L & rel_q <= 6L]
setorder(pnl, elem, t_id)

k_of  <- c(-8L:-1L, 1L:6L)
d_nms <- ifelse(k_of < 0L, paste0("es_m", abs(k_of)), paste0("es_p", k_of))
for (idx in seq_along(k_of)) {
  pnl[, (d_nms[idx]) := as.numeric(trat == 1L & rel_q == k_of[idx])]
}

# ------------------------------------------------------ 2. Estudo de evento ----
f_feols <- as.formula(paste("y ~", paste(d_nms, collapse = " + "), "| elem + month"))
es <- feols(f_feols, data = pnl, panel.id = ~ elem + t_id)

betahat <- as.numeric(coef(es)[d_nms])
names(betahat) <- d_nms

V_nw <- as.matrix(vcov(es, vcov = NW(3)))[d_nms, d_nms]

f_lm  <- as.formula(paste("y ~", paste(d_nms, collapse = " + "), "+ factor(elem) + factor(month)"))
m_lm  <- lm(f_lm, data = pnl)
stopifnot(max(abs(coef(m_lm)[d_nms] - betahat)) < 1e-8)
V_cr2 <- as.matrix(vcovCR(m_lm, cluster = pnl$elem, type = "CR2"))[d_nms, d_nms]

condicionar_sigma <- function(S, shrink = 0.05, tol = 1e-6) {
  S  <- 0.5 * (S + t(S))
  ev <- eigen(S, symmetric = TRUE, only.values = TRUE)$values
  if (min(ev) > tol) {
    return(list(S = S, regularizada = FALSE, cond = max(ev) / min(ev)))
  }
  S_sh <- (1 - shrink) * S + shrink * diag(diag(S))
  ev2  <- eigen(S_sh, symmetric = TRUE, only.values = TRUE)$values
  list(S = S_sh, regularizada = TRUE, cond = max(ev2) / min(ev2))
}

# -------------------------------------------- 3. Grade ampla Δ^RM (C-LF) ----
l_end    <- c(0, 0, 0, 0, 0.5, 0.5)   # fim da amostra (t = +5, +6)
l_avg    <- rep(1 / 6, 6)             # média pós (t = +1..+6)
Mbar_pos <- c(0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 1.00, 1.25)

run_rm_ampla <- function(V, npre, lvec, lab_v, lab_w, lab_l) {
  keep <- c((8L - npre + 1L):8L, 9L:14L)
  b    <- betahat[keep]
  pd   <- condicionar_sigma(V[keep, keep])
  S    <- pd$S

  orig <- constructOriginalCS(
    betahat = b, sigma = S,
    numPrePeriods = npre, numPostPeriods = 6L,
    l_vec = lvec, alpha = ALPHA
  )
  rm_raw <- createSensitivityResults_relativeMagnitudes(
    betahat = b, sigma = S,
    numPrePeriods = npre, numPostPeriods = 6L,
    method = "C-LF", Mbarvec = Mbar_pos,
    l_vec = lvec, alpha = ALPHA,
    gridPoints = 150L
  )

  rbind(
    data.table(
      variancia = lab_v, regularizada = pd$regularizada, cond_num = round(pd$cond, 1),
      janela = lab_w, alvo = lab_l, restricao = "original", parametro = 0.0,
      lb = as.numeric(orig$lb), ub = as.numeric(orig$ub)
    ),
    data.table(
      variancia = lab_v, regularizada = pd$regularizada, cond_num = round(pd$cond, 1),
      janela = lab_w, alvo = lab_l, restricao = "Delta_RM (C-LF)",
      parametro = c(0.0, as.numeric(rm_raw$Mbar)),
      lb = c(as.numeric(orig$lb), as.numeric(rm_raw$lb)),
      ub = c(as.numeric(orig$ub), as.numeric(rm_raw$ub))
    )
  )
}

grid <- data.table(
  v    = rep(c("NW(3)", "CR2"), each = 4L),
  npre = rep(c(4L, 4L, 8L, 8L), times = 2L),
  l    = rep(c("fim (t=+5,+6)", "média pós"), times = 4L)
)
vcov_list <- list("NW(3)" = V_nw, "CR2" = V_cr2)

cat("=== 1. Rodando grade ampla Δ^RM (C-LF) ===\n")
rm_list <- lapply(seq_len(nrow(grid)), function(i) {
  g <- grid[i]
  cat(sprintf("[%d/%d] %s | pré t=-%d..-1 | %s\n", i, nrow(grid), g$v, g$npre, g$l))
  flush.console()
  run_rm_ampla(
    V     = vcov_list[[g$v]],
    npre  = g$npre,
    lvec  = if (g$l == "média pós") l_avg else l_end,
    lab_v = g$v,
    lab_w = sprintf("pré t=-%d..-1", g$npre),
    lab_l = g$l
  )
})
tab_rm <- rbindlist(rm_list)
fwrite(tab_rm, "honestdid_resultados.csv")

# ------------------------------------ 4. Grade fina de ruptura (passo 0,01) ----
cat("\n=== 2. Rodando grade fina (passo 0,01) para valores exatos de ruptura M̄* ===\n")
fino <- function(npre, V, grid_mbar, lab_v) {
  keep <- c((8L - npre + 1L):8L, 9L:14L)
  pd   <- condicionar_sigma(V[keep, keep])
  r <- createSensitivityResults_relativeMagnitudes(
    betahat = betahat[keep], sigma = pd$S,
    numPrePeriods = npre, numPostPeriods = 6L,
    method = "C-LF", Mbarvec = grid_mbar,
    l_vec = l_end, alpha = ALPHA, gridPoints = 150L
  )
  idx <- which(r$ub >= 0)[1L]
  data.table(
    variancia      = lab_v,
    regularizada   = pd$regularizada,
    janela         = sprintf("pré t=-%d..-1", npre),
    alvo           = "fim (t=+5,+6)",
    Mbar_star_IC90 = as.numeric(r$Mbar[idx]),
    lb_no_cruzam   = round(as.numeric(r$lb[idx]), 2),
    ub_no_cruzam   = round(as.numeric(r$ub[idx]), 2)
  )
}

tab_brk <- rbindlist(list(
  fino(4L, V_nw,  seq(0.25, 0.40, by = 0.01), "NW(3)"),
  fino(8L, V_nw,  seq(0.10, 0.25, by = 0.01), "NW(3)"),
  fino(4L, V_cr2, seq(0.25, 0.40, by = 0.01), "CR2"),
  fino(8L, V_cr2, seq(0.10, 0.25, by = 0.01), "CR2")
))
fwrite(tab_brk, "honestdid_rupturas_finas.csv")
print(tab_brk)

# ---------------------------------------- 5. Δ^SD (FLCI, sem gridPoints) ----
cat("\n=== 3. Rodando Δ^SD (FLCI) para janelas recente e completa sob NW(3) ===\n")
run_flci_sd <- function(npre, V, lab_v) {
  keep <- c((8L - npre + 1L):8L, 9L:14L)
  pd   <- condicionar_sigma(V[keep, keep])
  sd_r <- createSensitivityResults(
    betahat = betahat[keep], sigma = pd$S,
    numPrePeriods = npre, numPostPeriods = 6L,
    method = "FLCI", Mvec = c(0, 1, 2),
    l_vec = l_end, alpha = ALPHA
  )
  data.table(
    variancia = lab_v,
    janela    = sprintf("pré t=-%d..-1", npre),
    alvo      = "fim (t=+5,+6)",
    M         = as.numeric(sd_r$M),
    ponto     = round(0.5 * (as.numeric(sd_r$lb) + as.numeric(sd_r$ub)), 2),
    lb        = round(as.numeric(sd_r$lb), 2),
    ub        = round(as.numeric(sd_r$ub), 2)
  )
}

tab_sd <- rbindlist(list(
  run_flci_sd(4L, V_nw, "NW(3)"),
  run_flci_sd(8L, V_nw, "NW(3)")
))
fwrite(tab_sd, "honestdid_flci_sd.csv")
print(tab_sd)

# -------------------------------------------------------------- 6. Figura ----
rm_plot <- tab_rm[restricao == "Delta_RM (C-LF)" & alvo == "fim (t=+5,+6)"]
rm_plot[, variancia := factor(variancia, levels = c("NW(3)", "CR2"))]

p <- ggplot(rm_plot, aes(parametro, ymin = lb, ymax = ub, fill = janela, color = janela)) +
  geom_ribbon(alpha = 0.22, linewidth = 0.45) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#444444") +
  facet_wrap(
    ~ variancia,
    labeller = labeller(variancia = c(
      "NW(3)" = "Panel NW(3) (posto completo)",
      "CR2"   = "CR2 poucos clusters (shrinkage 5%)"
    ))
  ) +
  labs(
    x = expression(bar(M)),
    y = "Efeito em t = +5, +6 (pontos log, ×100)",
    fill = "Janela prévia", color = "Janela prévia",
    title = expression("IC 90% de Rambachan e Roth (2023) — " * Delta^{RM} * " (C-LF)")
  ) +
  theme_minimal(base_family = "serif") +
  theme(legend.position = "bottom")

ggsave("honestdid_rm.png", p, width = 9.0, height = 4.2, dpi = 300)
cat("\nReplicação concluída com sucesso!\n")
