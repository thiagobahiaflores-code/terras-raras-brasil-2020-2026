# Pacote de Replicação — Controles Chineses de Exportação, Cunha de Preços e Viabilidade das Terras Raras Brasileiras (2020–2026)

**Autor:** Thiago Henrique Bahia Flores (PUC Minas)  
**Manuscrito:** `Artigo_Terras_Raras_Brasil_2020_2026-v8.docx`  
**Classificação JEL:** F13; L72; Q31; Q37  

Este repositório reúne as bases de dados públicas auditadas e os scripts em Python e R necessários para reproduzir integralmente todas as tabelas, equações e gráficos do artigo.

---

## 1. Estrutura dos arquivos

| Arquivo | Função | Saídas no artigo |
| :--- | :--- | :--- |
| `Precos_ACREI_transcricao_conferida.csv` | Série mensal ACREI (mai./2020–set./2026; 77 meses) de Pr, Nd, Tb, Dy e NdPr (CNY/kg) | Tabelas 1, 3, 5, 6, 7; Gráficos 1, 3, 4 |
| `Precos_ACREI_painel_final.csv` | Painel mensal completo de 9 óxidos ACREI (`Dy, Tb, Sm, Gd, Y, Nd, Pr, La, Ce`; 77 meses) | Tabelas 1, 4, 7; Gráfico 2 |
| `Dados_Terras_Raras_Atuais.xlsx` | Planilha-mestre com taxa de câmbio CNY/USD do FRED (jun./2012–set./2026, sem lacunas), séries conferidas e trilha de auditoria SHA-256 das 76 imagens originais da ACREI que cobrem os 77 meses (maio/2026 extraído da coluna do mês anterior do relatório de junho/2026, sem interpolação) | Seção 3.1; Tabelas 1, 5, 6 |
| `replicacao_tabelas_graficos.py` | Estatísticas descritivas, testes de cointegração (Engle–Granger e Johansen), regressão de desacoplamento com janelas móveis, placebos *leave-window-out* e data da quebra (Eq. 6), decomposição observado vs. DiD em painel com permutação exata para retornos e volatilidade (Eq. 7), Quadro 2 por base de preço, valor das cestas e *in situ*, *netback* pré e pós-IR (34%), crédito explícito de `Y`, `Gd` e `Sm` e sensibilidades | Tabelas 1, 3, 4 (Painéis A e B), 5, 6 e 7; Quadro 2; Gráficos 1, 3 e 4 |
| `regime_valoracao.py` | Modelo de dois regimes (controles vigentes vs. revogados, Eqs. 9–11), VPL esperado pós-IR, duração mínima $D^*$, custo esperado de pisos garantidores em duas datas-base ($t = L$ e valor presente de nov./2026) e Gráfico 5 | Tabelas 8 e 9; Gráfico 5 (`grafico5_carina_regime.png`) |
| `honestdid_replicacao_final.R` | Limites de identificação parcial de Rambachan e Roth (2023) no pacote `HonestDiD`: $\Delta^{RM}$ (C-LF, grade ampla e grade fina passo 0,01) e $\Delta^{SD}$ (FLCI, $M \in \{0, 1, 2\}$) sob `NW(3)` (posto completo 14) e `CR2` (encolhimento diagonal de 5%) | Tabela 4 (Painel C, linhas HonestDiD); insumos do Gráfico 2(b) |
| `pre_tendencias_honestdid.py` | Estudo de evento trimestral (Eq. 8), remoção de tendências lineares por elemento (2020–2025 e 2023–2025), inferência exata por permutação (126 combinações) e Gráfico 2 completo, lendo o painel (b) de `honestdid_resultados.csv` | Tabela 4 (Painel C, linhas de tendência); Gráfico 2 (`grafico2_event_study_honestdid.png`) |

---

## 2. Requisitos de ambiente

* **Python 3.10+:** `numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`, `openpyxl`.
* **R 4.3+:** `data.table`, `fixest`, `clubSandwich`, `ggplot2` e `HonestDiD` (instalável via `remotes::install_github("asheshrambachan/HonestDiD")`).

---

## 3. Ordem de execução

1. **Tabelas principais, DiD (Painéis A e B), Quadro 2, *netback*, sensibilidades e Gráficos 1, 3 e 4:**
   ```bash
   python replicacao_tabelas_graficos.py
   ```
2. **Valoração sob risco de regime e Gráfico 5 (Tabelas 8 e 9):**
   ```bash
   python regime_valoracao.py
   ```
3. **Limites de sensibilidade `HonestDiD` (Tabela 4C; cerca de 2 a 4 minutos):**
   ```r
   source("honestdid_replicacao_final.R")
   ```
4. **Estudo de evento, tendências lineares prévias e Gráfico 2 (Tabela 4C):** rode após o passo 3, pois o painel (b) lê `honestdid_resultados.csv`.
   ```bash
   python pre_tendencias_honestdid.py
   ```

Principais resultados verificados:
* **DiD em painel (Eq. 7):** queda observada de 28,1% (−32,9 pts log) na razão das médias geométricas; efeito DiD acumulado em 18 meses de −42,3 pts log (−34,5%, $p_{\text{perm}} = 0{,}016$ unilateral; $0{,}024$ bilateral); queda de volatilidade de −2,56 pts log ($p_{\text{perm}} = 0{,}016$).
* **`HonestDiD` (`fim (t = +5, +6)`, IC 90%):** $\Delta^{RM}$ (C-LF, `NW(3)`): $\bar{M}^* = 0{,}33$ (`pré t = −4..−1`) e $\bar{M}^* = 0{,}21$ (`pré t = −8..−1`); `CR2` (shrinkage 5%): $0{,}37$ e $0{,}18$; $\Delta^{SD}$ (FLCI, $M = 0$, `NW(3)`): `−18,8` (`[−46,2; +8,5]`) e `−26,5` (`[−48,2; −4,8]`).
* **Dois regimes (Tabelas 8 e 9):** duração mínima esperada dos controles para Carina $D^* = 13{,}1$ anos (FS) ou $5{,}0$ anos (set./2026) com $L = 0$ ($17{,}8$ e $7{,}5$ anos com $L = 2$); custo esperado do piso ($D = 5$ anos) em valor presente de nov./2026 de US$ 371 M ($L = 0$) a US$ 496 M ($L = 2$; US$ 579 M avaliados em $t = 2$).

---

## 4. Licença e citação

Os scripts são disponibilizados sob licença **MIT**, e a documentação sob **CC-BY 4.0**. Os preços são transcrições das tabelas de referência publicadas pela China Rare Earth Industry Association (ACREI), e o câmbio provém do FRED (Federal Reserve Bank of St. Louis); os direitos sobre essas séries pertencem às fontes originais, e as transcrições são disponibilizadas exclusivamente para fins de replicação acadêmica. Ao utilizar este pacote, cite o artigo correspondente (preprint SSRN / DOI Zenodo) e as fontes originais dos dados.
