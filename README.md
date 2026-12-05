# Previsão de Preços de Imóveis na Califórnia — Machine Learning de Ponta a Ponta

Projeto completo de aprendizado supervisionado (regressão) para estimar o valor mediano de imóveis residenciais por distrito censitário na Califórnia, estruturado de ponta a ponta desde a exploração dos dados até o ajuste de hiperparâmetros, análise de erros e serialização do pipeline final.

---

## Contexto Acadêmico e Autoria

Projeto desenvolvido na disciplina **Inteligência Artificial e Computacional**, sob orientação do **Prof. Gustavo Prado**, tendo como referência metodológica o Capítulo 2 de *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (Aurélien Géron).

O notebook está organizado com divisão clara entre o roteiro base de aula e o desenvolvimento autoral:

- **Parte I — Estudo Guiado em Aula (Seções 0 a 13):** roteiro prático conduzido em sala pelo Prof. Gustavo Prado cobrindo preparação dos dados, divisão treino/teste, `Pipeline` no Scikit-Learn, validação cruzada e avaliação final, incluindo a redação própria do relatório técnico na **Seção 11**.
- **Parte II — Desafios Complementares de Implementação *(Desenvolvimento Autoral)*:**
  - **Desafio 1 (Engenharia de Atributos):** implementação de transformador customizado com `bedrooms_per_room` e avaliação comparativa via validação cruzada.
  - **Desafio 2 (Amostragem Estratificada):** comparação quantitativa entre amostragem aleatória, por hash de ID (`crc32`) e estratificada (`StratifiedShuffleSplit`).
  - **Desafio 3 (Ajuste de Hiperparâmetros):** busca expandida com `RandomizedSearchCV` no `RandomForestRegressor`, reduzindo o RMSE de validação cruzada para **US$ 49.879,84**.
  - **Desafio 4 (Análise de Erros):** investigação dos 10 maiores resíduos fora da amostra (`cross_val_predict`) e análise do impacto do teto censitário de US$ 500.001.
- **Parte III & Conclusões Finais *(Desenvolvimento Autoral)*:** discussão conceitual sobre aprendizado supervisionado, prevenção de *data leakage*, MAE vs. RMSE, `Pipeline` e *overfitting*, além da síntese executiva dos resultados.

---

## Sobre o Conjunto de Dados

- **Arquivo:** `data/housing.csv` (também baixado automaticamente pelo notebook caso não esteja presente localmente)
- **Origem:** Censo da Califórnia de 1990 ([repositório oficial de referência](https://github.com/ageron/handson-ml/tree/master/datasets/housing))
- **Dimensões:** 20.640 registros × 10 atributos
- **Unidade de análise:** Distrito censitário (*block group*)
- **Variável-alvo:** `median_house_value` (valor mediano dos imóveis em dólares, truncado em US$ 500.001 na base original)
- **Atributos preditores:** `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income` e `ocean_proximity`

---

## Etapas Desenvolvidas no Projeto

1. **Inspeção inicial e distribuições:** análise de tipos, valores ausentes (`total_bedrooms`), estatísticas descritivas e histogramas.
2. **Prevenção de *Data Leakage* e Amostragem Estratificada:** separação do conjunto de teste (20%) **antes** da análise exploratória aprofundada, estratificando pelas faixas de renda mediana (`income_cat`) e comparando com divisões aleatória e por hash de ID.
3. **Análise Exploratória de Dados (EDA):** visualização geográfica ponderada por população e preço, matriz de correlação de Pearson e investigação de assimetrias.
4. **Engenharia de Atributos e Pipelines:** criação de transformador customizado (`RazoesHabitacionais`) compatível com Scikit-Learn para gerar razões por domicílio (`rooms_per_household`, `bedrooms_ratio` e `people_per_household`), integrado a um `ColumnTransformer` com imputação (`SimpleImputer`), padronização (`StandardScaler`) e codificação categórica (`OneHotEncoder`).
5. **Modelagem e Validação Cruzada:** comparação entre baseline ingênuo (`DummyRegressor`), `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor` e `VotingRegressor`.
6. **Ajuste de Hiperparâmetros e Análise de Resíduos:** otimização via `GridSearchCV` e `RandomizedSearchCV`, inspeção dos maiores erros fora da amostra (`cross_val_predict`) — identificando o efeito do teto censitário de US$ 500.001 — e avaliação única no conjunto de teste.
7. **Desafios Complementares:** experimentos adicionais de criação de variáveis, comparação formal de estratégias de amostragem, refinamento de hiperparâmetros e discussão conceitual.

---

## Principais Resultados

### Comparação de Modelos (Validação Cruzada — 5 dobras)

| Modelo | RMSE Médio (CV) | Desvio Padrão (CV) |
| :--- | :---: | :---: |
| **Random Forest (base)** | **US$ 50.774,94** | US$ 836,60 |
| Regressão Linear | US$ 68.433,86 | US$ 807,47 |
| Árvore de Decisão | US$ 70.380,38 | US$ 1.774,69 |
| Referência (`DummyRegressor` — média) | US$ 115.702,28 | US$ 521,93 |

### Otimização e Avaliação Final no Conjunto de Teste

Após o ajuste fino do `RandomForestRegressor` com `RandomizedSearchCV` (`n_estimators=112`, `max_features=7`, `min_samples_leaf=1`), o pipeline final alcançou no conjunto de teste (dados inéditos):

- **RMSE no Teste:** `US$ 46.911,55`
- **MAE no Teste:** `US$ 31.257,95`
- **R² no Teste:** `0,831` *(explica ~83,1% da variância dos valores medianos)*

*(No desafio complementar de busca estendida de hiperparâmetros, o RMSE de validação cruzada chegou a **US$ 49.879,84** com `n_estimators=121`, `max_features=8` e `min_samples_leaf=2`).*

---

## Estrutura do Repositório

```text
California-Housing-ML/
├── data/
│   └── housing.csv                 # Base de dados California Housing
├── models/
│   └── .gitkeep                    # Pasta onde o pipeline treinado (.joblib) é salvo localmente
├── Projeto_ML_California.ipynb     # Notebook principal com código, gráficos e análises
├── requirements.txt                # Dependências Python do projeto
└── README.md                       # Documentação do projeto
```

> **Nota:** o modelo serializado (`models/modelo_california.joblib`, ~162 MB) é ignorado no controle de versão por exceder o limite de 100 MB por arquivo do GitHub, sendo gerado automaticamente ao executar a seção 12 do notebook.

---

## Como Executar Localmente

### Pré-requisitos
- **Python 3.11+** instalado

### Passo a passo

1. **Clone o repositório:**
   ```bash
   git clone https://github.com/Jose-Net0/California-Housing-ML.git
   cd California-Housing-ML
   ```

2. **Crie e ative um ambiente virtual:**
   - **Windows (PowerShell):**
     ```powershell
     py -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instale as dependências:**
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Inicie o JupyterLab e abra o notebook:**
   ```bash
   jupyter lab Projeto_ML_California.ipynb
   ```

---

## Tecnologias Utilizadas

- **Python 3.11**
- **Pandas & NumPy** — manipulação de dados e operações vetoriais
- **Matplotlib** — visualizações estatísticas e geográficas
- **Scikit-Learn & SciPy** — pipelines, pré-processamento, modelos e busca de hiperparâmetros
- **Joblib** — persistência do pipeline completo
- **JupyterLab** — ambiente interativo de desenvolvimento e documentação

---

## Créditos e Referências

- **Disciplina:** Inteligência Artificial e Computacional — **Prof. Gustavo Prado**
- **Bibliografia e Dataset:** Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* ([repositório oficial](https://github.com/ageron/handson-ml))
- Repositório disponibilizado para fins educacionais e de portfólio acadêmico.

## Alguma Coisa

- Teste de comandos do git