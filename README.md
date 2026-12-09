# Análise de Risco de Crédito com LLM e Z3

Sistema híbrido de apoio à decisão para análise de concessão de crédito, desenvolvido como trabalho prático da disciplina de **Lógica para Computação** (IFCE). O projeto combina a flexibilidade de Modelos de Linguagem de Grande Escala (**Gemini / `google-genai`**) para interação em linguagem natural com o rigor matemático do SMT solver **Z3** para garantir a conformidade lógica das decisões extraídas de uma Árvore de Decisão.

## Objetivo

Integrar aprendizado de máquina, raciocínio simbólico e processamento de linguagem natural em um fluxo auditável:

1. **Árvore de Decisão (`scikit-learn`):** Treinada sobre o *Credit Risk Dataset* com profundidade controlada (`max_depth=4`) para classificar solicitações entre baixo risco (`loan_status = 0`, aprovado) e alto risco (`loan_status = 1`, negado).
2. **Extração Simbólica (`Z3 Solver`):** Conversão automática de todos os caminhos da árvore treinada em implicações lógicas no Z3, acrescidas de restrições globais de domínio e consistência matemática (como `loan_amnt == loan_percent_income * person_income` quando `person_income > 0`).
3. **Interface Conversacional (`google-genai` + `Pydantic`):** Extração estruturada de intenções e atributos a partir de mensagens em português, execução das consultas formais no Z3, *retry* para falhas transitórias da API e formatação de respostas sem expor termos internos de modelagem ao usuário final.

## Funcionalidades

O sistema suporta quatro fluxos principais de consulta fundamentados no modelo lógico e nas restrições do domínio, além de validação explícita de entrada:

* **Análise de Risco (`risk_check`):** Avalia se uma solicitação completa resulta em aprovação (`loan_status == 0`) ou negação (`loan_status == 1`) de acordo com as regras da árvore, ou se ambos os cenários ainda são satisfatíveis.
* **Detecção de Informações Incompletas (`completeness`):** Identifica quando os dados fornecidos são insuficientes para uma conclusão segura — exigindo base financeira mínima na consulta de completude antes de afirmar aprovação —, deriva o percentual comprometido da renda quando renda e valor são informados, omite esse percentual quando a renda falta e trata a classificação de risco (`loan_grade`) como variável livre no Z3 quando não informada pelo usuário.
* **Explicação Contrafactual (`counterfactual`):** Verifica se existe atribuição satisfatível que leve à aprovação (`loan_status == 0`) mantendo os parâmetros fixados, destacando alterações ou condições em variáveis livres que viabilizam a aprovação, ou informando quando não há solução viável.
* **Otimização de Crédito (`optimize_loan_amount`):** Utiliza o `Optimize` do Z3 para calcular o valor máximo de empréstimo (`loan_amnt`) compatível com aprovação (`loan_status == 0`), mantendo as informações fornecidas e as restrições do modelo.
* **Validação Explícita de Domínio e Consistência:** Verifica tipos, limites de domínio das variáveis e a relação entre valor do empréstimo, renda anual e percentual comprometido antes de acionar o solver.

## Estrutura do Projeto

```text
projeto-logicomp-2026/
├── data/
│   └── credit_risk_dataset.csv       # Base de dados (não versionada no Git)
├── artifacts/
│   └── decision_tree_bundle.joblib   # Modelo treinado e metadados (gerado automaticamente)
├── train_tree.py                     # Pré-processamento, treino da árvore (max_depth=4) e exportação do bundle
├── tree_to_z3.py                     # Conversão da árvore em regras Z3 e restrições de domínio
├── z3_queries.py                     # Validação explícita e consultas (completude, contrafactual, otimização)
├── llm_interface.py                  # Extração estruturada, retry e geração de respostas via google-genai
├── main.py                           # Orquestrador CLI (modo interativo, --verbose e --samples)
├── requirements.txt                  # Dependências Python do projeto
└── README.md
```

## Dataset

* **Base:** [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) (32.581 registros e 12 colunas: 11 atributos preditores mais a variável-alvo `loan_status`; registros com valores ausentes são removidos no pré-processamento).
* **Atributos:** Idade (`person_age`), renda anual (`person_income`), situação de moradia (`person_home_ownership`), tempo de emprego (`person_emp_length`), finalidade (`loan_intent`), classificação de risco (`loan_grade`), valor solicitado (`loan_amnt`), taxa de juros (`loan_int_rate`), comprometimento da renda (`loan_percent_income`), histórico de inadimplência (`cb_person_default_on_file`) e tempo de histórico de crédito (`cb_person_cred_hist_length`).

## Como Executar

### 1. Clonar o repositório e criar o ambiente virtual

```bash
git clone https://github.com/souza-rubens/projeto-logicomp-2026.git
cd projeto-logicomp-2026
python -m venv .venv
# No fish:
source .venv/bin/activate.fish
# No bash/zsh:
# source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Preparar o dataset e a chave da API

1. Coloque o arquivo `credit_risk_dataset.csv` dentro da pasta `data/`.
2. Crie um arquivo `.env` na raiz do projeto com sua chave da API do Gemini:

```env
GEMINI_API_KEY=sua_chave_aqui
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 3. Executar a aplicação

Você pode rodar diretamente o `main.py` — caso `artifacts/decision_tree_bundle.joblib` ainda não exista, o modelo será treinado e salvo automaticamente na primeira execução:

```bash
# Modo conversacional interativo
python main.py

# Modo interativo exibindo intenção, entradas mapeadas e retorno bruto do Z3
python main.py --verbose

# Bateria automática de cenários de teste
python main.py --samples --verbose
```

Também é possível executar cada módulo isoladamente para inspeção técnica:

```bash
python train_tree.py   # Treina a árvore e gera o bundle em artifacts/
python tree_to_z3.py   # Exibe todas as regras lógicas extraídas da árvore
python z3_queries.py   # Executa testes diretos no solver Z3
```
