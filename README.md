# Análise de Risco de Crédito com LLM e Z3

Sistema híbrido de apoio à decisão para análise de concessão de crédito, desenvolvido como trabalho prático da disciplina de **Lógica para Computação**. O projeto combina a flexibilidade de Modelos de Linguagem de Grande Escala (**LLMs**) para interação em linguagem natural com o rigor matemático do SMT solver **Z3** para garantir a conformidade lógica das decisões[cite: 1].

## 🎯 Objetivo

Investigar e implementar a integração entre aprendizado de máquina, raciocínio simbólico e processamento de linguagem natural[cite: 1]:
1. **Árvore de Decisão (`scikit-learn`):** Treinada sobre dados reais de risco de crédito (`Credit Risk Dataset`) para classificar solicitações entre baixo risco (`loan_status = 0`, aprovado) e alto risco (`loan_status = 1`, negado)[cite: 1, 2, 3].
2. **Extração Simbólica (`Z3 Solver`):** Conversão automática de todos os caminhos da árvore treinada em fórmulas lógicas (implicações), respeitando restrições de domínio e relações matemáticas entre variáveis (como a proporção entre valor do empréstimo e renda)[cite: 3, 5].
3. **Interface Conversacional (`LLM`):** Interpretação das solicitações dos usuários em linguagem natural para extração de atributos estruturados, execução de consultas formais no Z3 e tradução dos resultados de volta ao usuário[cite: 1, 3].

## ✨ Funcionalidades

O sistema suporta quatro fluxos principais de consulta fundamentados no modelo lógico[cite: 3, 4]:

* **Análise de Risco:** Avalia se uma solicitação completa resulta em aprovação ou negação de acordo com as regras da árvore[cite: 3].
* **Detecção de Informações Incompletas:** Identifica quando os dados fornecidos são insuficientes para uma decisão conclusiva (quando tanto aprovação quanto negação ainda são satisfatíveis) e solicita os atributos faltantes[cite: 4].
* **Explicação Contrafactual:** Para pedidos negados, utiliza o Z3 para encontrar alterações viáveis nos atributos do solicitante ou nas condições do empréstimo que inverteriam o resultado para aprovação[cite: 4, 5].
* **Otimização de Crédito:** Calcula o valor máximo de empréstimo (`loan_amnt`) que o usuário pode solicitar mantendo suas demais características inalteradas e garantindo a classificação de baixo risco[cite: 4, 5].

## 📊 Dataset

* **Base:** [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) (32.581 registros e 12 atributos)[cite: 1, 2].
* **Atributos principais:** Idade, renda anual, situação de moradia, tempo de emprego, finalidade e grau do empréstimo, valor solicitado, taxa de juros, comprometimento de renda (`loan_percent_income`), histórico de inadimplência e tempo de histórico de crédito[cite: 2].

## 🛠️ Tecnologias Utilizadas

* **Python 3**
* **Scikit-Learn & Pandas** (pré-processamento, treinamento e avaliação da `DecisionTreeClassifier`)[cite: 3]
* **Z3 Theorem Prover (`z3-solver`)** (verificação de satisfatibilidade, consequência lógica e otimização)[cite: 1, 5]
* **LLM API** (extração de entidades/parâmetros e geração de respostas explicativas)[cite: 3]

## 🚀 Como Executar

*(Adicione aqui as instruções específicas de instalação e execução assim que estruturar os arquivos do projeto)*

```bash
# Exemplo de estrutura sugerida
pip install -r requirements.txt
python main.py
