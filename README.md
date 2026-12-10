# Pacote de Replicação — Quanto tempo precisa durar a cunha? Controles chineses de exportação e valor de projetos brasileiros de terras raras sob risco de reversão

**Autor:** Thiago Henrique Bahia Flores, bacharel em Ciências Econômicas (PUC Minas)  
**Manuscrito:** `Artigo_Terras_Raras_Brasil_2020_2026-v10.docx`  
**Classificação JEL:** F13; L72; Q31; Q37

Este repositório reúne as bases de dados e os scripts em Python e R que reproduzem todas as tabelas, equações e gráficos do artigo.

---

## 1. Estrutura dos arquivos

| Arquivo | Função | Saídas no artigo |
| :--- | :--- | :--- |
| `Precos_ACREI_transcricao_conferida.csv` | Série mensal ACREI (mai./2020–set./2026; 77 meses) de Pr, Nd, Tb, Dy e NdPr (CNY/kg) | Tabelas 1, 3, 5, 6, 7; Gráficos 1, 3, 4 |
| `Precos_ACREI_painel_final.csv` | Painel mensal de 9 óxidos ACREI (`Dy, Tb, Sm, Gd, Y, Nd, Pr, La, Ce`; 77 meses) | Tabelas 1, 4; Gráfico 2 |
| `Dados_Terras_Raras_Atuais.xlsx` | Planilha-mestre com câmbio CNY/USD do FRED (jun./2012–set./2026, sem lacunas), controles e trilha de auditoria SHA-256 das 76 imagens da ACREI que cobrem os 77 meses (maio/2026 extraído da coluna do mês anterior do relatório de junho/2026, sem interpolação) | Seção 3.1; Tabelas 1, 5, 6 |
| `replicacao_tabelas_graficos.py` | Estatísticas descritivas, regressão de desacoplamento com janelas móveis e placebos (Eq. 6), DiD em painel com permutação exata para retornos e volatilidade (Eq. 7), valor das cestas e *in situ*, *netback* pré e pós-IR e sensibilidades | Tabelas 1, 3, 4 (Painéis A e B), 5, 6 e 7; Gráficos 1, 3 e 4 |
| `regime_valoracao.py` | Modelo de dois regimes (Eqs. 9–11): VPL esperado pós-IR, duração mínima D*, custo esperado de pisos de preço e Gráfico 5 | Tabelas 8 e 9; Gráfico 5 |
| `honestdid_replicacao_final.R` | Limites de Rambachan e Roth (2023) no pacote `HonestDiD`: Δ^RM (C-LF, grade ampla e grade fina de passo 0,01) e Δ^SD (FLCI, M ∈ {0, 1, 2}) sob `NW(3)` e `CR2` (encolhimento diagonal de 5%) | Tabela 4 (Painel C, linhas HonestDiD) |
| `honestdid_resultados.csv` | Saída do script R (grade ampla), incluída para que o Gráfico 2 possa ser refeito só com Python | Gráfico 2(b) |
| `pre_tendencias_honestdid.py` | Estudo de evento trimestral (Eq. 8), tendências lineares por elemento (2020–2025 e 2023–2025), permutação exata (126 combinações) e Gráfico 2 completo | Tabela 4 (Painel C, linhas de tendência); Gráfico 2 |

---

## 2. Requisitos

* **Python 3.10+:** `numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`, `openpyxl`.
* **R 4.3+:** `data.table`, `fixest`, `clubSandwich`, `ggplot2` e `HonestDiD` (`remotes::install_github("asheshrambachan/HonestDiD")`).

```bash
pip install numpy pandas scipy statsmodels matplotlib openpyxl
```

---

## 3. Ordem de execução

1. **Tabelas 1, 3, 4 (A e B), 5, 6 e 7; Gráficos 1, 3 e 4:**
   ```bash
   python replicacao_tabelas_graficos.py
   ```
2. **Valoração sob risco de regime (Tabelas 8 e 9; Gráfico 5):**
   ```bash
   python regime_valoracao.py
   ```
3. **Limites `HonestDiD` (Tabela 4, Painel C; cerca de 2 a 4 minutos):**
   ```r
   source("honestdid_replicacao_final.R")
   ```
4. **Estudo de evento e Gráfico 2:** rode depois do passo 3, porque o painel (b) lê `honestdid_resultados.csv`.
   ```bash
   python pre_tendencias_honestdid.py
   ```

Números de referência do `HonestDiD` (efeito em t = +5, +6; IC 90%):
* Δ^RM (C-LF, `NW(3)`): M̄* = 0,33 (pré t = −4..−1) e M̄* = 0,21 (pré t = −8..−1).
* Δ^RM (C-LF, `CR2`, encolhimento diagonal de 5%): M̄* = 0,37 e M̄* = 0,18.
* Δ^SD (FLCI, M = 0, `NW(3)`): −18,8 [−46,2; +8,5] (pré t = −4..−1) e −26,5 [−48,2; −4,8] (pré t = −8..−1).

---

## 4. Licença e citação

Os scripts são disponibilizados sob licença MIT (arquivo `LICENSE`), e a documentação sob CC-BY 4.0. Os preços são transcrições das tabelas de referência publicadas pela China Rare Earth Industry Association (ACREI), e o câmbio vem do FRED (Federal Reserve Bank of St. Louis); os direitos sobre essas séries pertencem às fontes originais, e as transcrições são disponibilizadas apenas para replicação acadêmica. Ao utilizar este pacote, cite o artigo (preprint SSRN / DOI Zenodo, ver `CITATION.cff`) e as fontes originais dos dados.
