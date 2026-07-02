# Predição de Mortalidade por Doença de Chagas usando Algoritmo Genético e Naive Bayes (GA-NB)

Este repositório contém a implementação de um projeto para a disciplina de **Computação Inteligente** do curso de **Licenciatura em Computação** da **Universidade de Pernambuco (UPE)** - 3° Período.

O objetivo do projeto é a replicação e análise de uma abordagem que combina **Algoritmos Genéticos (GA)** com o classificador **Naive Bayes (NB)** para a predição de mortalidade em pacientes acometidos pela Doença de Chagas. O GA é utilizado para realizar a seleção simultânea de características (features) e instâncias de treinamento, visando otimizar a capacidade preditiva do modelo e reduzir a dimensionalidade.

---

## 📌 Visão Geral do Projeto

A abordagem consiste em duas frentes principais:
1. **Baseline (`baseline_nb.py`)**: Um classificador Naive Bayes (GaussianNB) tradicional, avaliado em 10 divisões estratificadas de treino/teste (80/20), servindo como termo de comparação.
2. **GA-NB (`ga_nb.py`)**: A aplicação de um Algoritmo Genético (via biblioteca `pymoo`) que otimiza conjuntamente:
   - **Seleção de Características (Feature Selection)**: Escolha do melhor subconjunto de variáveis clínicas.
   - **Seleção de Instâncias (Instance Selection)**: Filtragem das amostras de treinamento mais representativas.

### 🛡️ Tratamento de Vazamento de Dados (Data Leakage)
Ambos os scripts contam com um mecanismo de remoção de variáveis de vazamento (leakage). Variáveis como `marcapassoNovo`, `DependNOVA` e todas as colunas de "Onda 2" (`o2_`) são descartadas preventivamente para evitar a inflação artificial das métricas de acurácia.

---

## 📂 Estrutura de Arquivos

* **`baseline_nb.py`**: Script contendo a avaliação do modelo Naive Bayes puro de referência sob as sementes de 1 a 10.
* **`ga_nb.py`**: Script principal que executa a otimização com Algoritmo Genético integrado ao Naive Bayes, salvando os melhores subconjuntos de atributos/instâncias avaliados em validação cruzada simulada e testando no conjunto restante.
* **`requirements.txt`**: Dependências de pacotes Python necessárias para a execução do projeto.
* **`X_train.npy` / `X_test.npy`**: Matrizes de features divididas para treinamento e teste.
* **`y_train.npy` / `y_test.npy`**: Vetores de classes (óbito ou sobrevivência).
* **`nomes_features.npy`**: Arquivo contendo os rótulos de cada uma das colunas correspondentes às variáveis clínicas no dataset.
* **`documento.xls`**: Dados ou metadados brutos que originaram o conjunto de treinamento.

---

## 🛠️ Pré-requisitos e Instalação

Certifique-se de possuir o **Python 3.8+** instalado em sua máquina.

1. **Clonar o Repositório**:
   ```bash
   git clone <URL_DO_REPOSITORIO>
   cd ga_nb_predicao_mortalidade_chagas
   ```

2. **Criar um Ambiente Virtual (Recomendado)**:
   - No Windows:
     ```powershell
     python -m venv venv
     .\venv\Scripts\activate
     ```
   - No Linux/macOS:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Instalar as Dependências**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Como Executar

### 1. Rodando o Modelo Baseline (Naive Bayes Puro)
Para avaliar o classificador sem otimização evolutiva:
```bash
python baseline_nb.py
```
Isso imprimirá uma tabela no terminal com os resultados das 10 execuções estratificadas, computando métricas como:
- **Acc** (Acurácia)
- **R+** / **P+** / **F1+** (Recall, Precisão e F1-score para a classe Óbito)
- **F2** (F2-score para a classe Óbito)
- **R-** / **P-** / **F1-** (Recall, Precisão e F1-score para a classe Sobrevivente)
- **AUC-ROC**

### 2. Rodando o Algoritmo Genético + Naive Bayes (GA-NB)
Para executar a otimização conjunta de atributos e instâncias:
```bash
python ga_nb.py
```
O GA rodará sob as 10 sementes descritas no artigo científico base, otimizando uma função de aptidão baseada na média harmônica dos F1-scores de ambas as classes, penalizada linearmente pelo número de atributos selecionados para evitar overfitting. Os resultados finais consolidados de cada execução e a média de atributos e instâncias finais serão exibidos ao final do processo.

---

## 📊 Métricas e Resultados

Os scripts são projetados para computar e formatar os resultados em tabelas de fácil visualização direto no terminal, simulando o formato das tabelas de experimentos de artigos de referência da área.

---

*Trabalho desenvolvido para a disciplina de Computação Inteligente - UPE.*
