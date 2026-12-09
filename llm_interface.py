from __future__ import annotations

import json
import os
import time
from typing import Any, Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

IntentType = Literal[
    "risk_check",
    "completeness",
    "counterfactual",
    "optimize_loan_amount",
]


class ExtractedCreditRequest(BaseModel):
    intent: IntentType = Field(
        description=(
            "Intenção principal: 'risk_check' para avaliar se um pedido específico será "
            "aprovado/negado ou o risco; 'completeness' quando o usuário pergunta explicitamente "
            "se faltam dados ou se já dá para decidir; 'counterfactual' para perguntar o que "
            "precisaria mudar para aprovar; 'optimize_loan_amount' para perguntar o maior valor "
            "ou limite máximo de empréstimo que pode ser aprovado/solicitado sem alto risco/negativa."
        )
    )
    person_age: float | None = Field(default=None, description="Idade da pessoa em anos.")
    person_income: float | None = Field(default=None, description="Renda anual da pessoa.")
    person_home_ownership: str | None = Field(
        default=None,
        description="Situação de moradia conforme o dataset (ex.: RENT, OWN, MORTGAGE, OTHER).",
    )
    person_emp_length: float | None = Field(
        default=None, description="Tempo de emprego/experiência profissional em anos."
    )
    loan_intent: str | None = Field(
        default=None,
        description="Finalidade do empréstimo conforme o dataset (ex.: PERSONAL, EDUCATION, MEDICAL, VENTURE, HOMEIMPROVEMENT, DEBTCONSOLIDATION).",
    )
    loan_grade: str | None = Field(
        default=None, description="Nota/categoria do empréstimo no dataset (ex.: A, B, C, D, E, F, G)."
    )
    loan_amnt: float | None = Field(default=None, description="Valor solicitado do empréstimo.")
    loan_int_rate: float | None = Field(default=None, description="Taxa de juros do empréstimo.")
    loan_percent_income: float | None = Field(
        default=None,
        description="Percentual/proporção da renda comprometida pelo empréstimo (ex.: 0.25 para 25%).",
    )
    cb_person_default_on_file: str | None = Field(
        default=None, description="Histórico de inadimplência no cadastro ('Y' ou 'N')."
    )
    cb_person_cred_hist_length: float | None = Field(
        default=None, description="Tempo de histórico de crédito em anos."
    )


def _generate_with_retry(
    client: genai.Client,
    model_name: str,
    contents: str,
    config: types.GenerateContentConfig,
    max_retries: int = 4,
    base_delay: float = 2.0,
) -> Any:
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            if ("503" in msg or "UNAVAILABLE" in msg or "429" in msg) and attempt < max_retries - 1:
                time.sleep(base_delay * (attempt + 1))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def get_genai_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Chave da API não encontrada. Defina GEMINI_API_KEY no ambiente ou no arquivo .env."
        )
    return genai.Client(api_key=api_key)


def _map_categorical_labels(
    extracted: ExtractedCreditRequest,
    category_mappings: dict[str, dict[str, int]],
) -> dict[str, Any]:
    known_inputs: dict[str, Any] = {}
    raw_dict = extracted.model_dump(exclude={"intent"})

    for key, val in raw_dict.items():
        if val is None:
            continue

        if key in category_mappings and isinstance(val, str):
            mapping = category_mappings[key]
            normalized = val.strip().upper()
            matched_code: int | None = None
            for label, code in mapping.items():
                if str(label).strip().upper() == normalized:
                    matched_code = int(code)
                    break

            if matched_code is not None:
                known_inputs[key] = matched_code
            else:
                known_inputs[key] = val
        else:
            known_inputs[key] = val

    return known_inputs


def extract_intent_and_inputs(
    user_message: str,
    category_mappings: dict[str, dict[str, int]],
    client: genai.Client | None = None,
    model_name: str = DEFAULT_MODEL,
) -> tuple[IntentType, dict[str, Any], ExtractedCreditRequest]:
    genai_client = client or get_genai_client()

    system_instruction = (
        "Você extrai intenção e atributos de solicitação de crédito em português para um "
        "motor lógico Z3. Preencha apenas os campos explícitos ou claramente expressos na "
        "mensagem do usuário; use null quando não informado. Se o usuário mencionar percentual "
        "de renda (ex.: 20%), converta para proporção decimal quando fizer sentido (0.20), "
        "mas não invente valores ausentes."
    )

    response = _generate_with_retry(
        client=genai_client,
        model_name=model_name,
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=ExtractedCreditRequest,
            temperature=0.0,
        ),
    )

    if not response.text:
        raise RuntimeError("O modelo não retornou conteúdo estruturado.")

    parsed = ExtractedCreditRequest.model_validate_json(response.text)
    known_inputs = _map_categorical_labels(parsed, category_mappings)
    return parsed.intent, known_inputs, parsed


def format_z3_response(
    user_message: str,
    intent: IntentType,
    known_inputs: dict[str, Any],
    z3_result: dict[str, Any],
    client: genai.Client | None = None,
    model_name: str = DEFAULT_MODEL,
) -> str:
    genai_client = client or get_genai_client()

    system_instruction = (
        "Você é o assistente conversacional de um sistema de análise de crédito. Responda "
        "exclusivamente em português, de forma clara, objetiva e fiel estritamente aos dados "
        "fornecidos no payload.\n"
        "Regras obrigatórias:\n"
        "1. Nunca mencione 'árvore de decisão', 'folhas', 'nós' ou termos internos de modelagem "
        "na resposta ao usuário; apenas informe quando mais informações são necessárias.\n"
        "2. Nunca invente decisões, números ou regras que não estejam no payload.\n"
        "3. Nunca exiba nomes técnicos de variáveis ou colunas em inglês (como person_income, "
        "person_age, loan_grade, loan_amnt, loan_status, etc.) na resposta; use sempre os "
        "rótulos em português presentes em 'missing_candidates_pt' ou traduza qualquer termo "
        "para português natural.\n"
        "4. APENAS quando 'resultado_z3.status' for 'incomplete':\n"
        "   - Se 'missing_candidates_pt' tiver itens, informe que mais informações são "
        "necessárias e liste apenas os itens de 'missing_candidates_pt' como informações "
        "ainda não fornecidas que podem influenciar a análise — nunca os chame de 'obrigatórios'.\n"
        "   - Se 'missing_candidates_pt' estiver vazia, explique que os dados pessoais e "
        "do pedido já foram considerados, mas a conclusão depende da classificação interna de "
        "risco atribuída à operação pela instituição (ou da nota de crédito no cadastro, caso "
        "o cliente a tenha).\n"
        "5. Quando 'intencao_detectada' for 'counterfactual' e 'resultado_z3.found' for true:\n"
        "   - Se 'changed_from_input' tiver alterações, destaque essas mudanças.\n"
        "   - Se 'changed_from_input' estiver vazio, explique quais condições nos atributos "
        "não informados (como situação de moradia, ausência de inadimplência ou classificação "
        "de risco da operação, conforme 'suggested_assignment') permitiriam a aprovação, sem "
        "citar frações brutas como '271/50' nem valores arbitrários de idade ou tempo de emprego "
        "que não tenham sido mencionados.\n"
        "6. Quando 'resultado_z3.status' for 'inconsistent_or_unsat' ou quando 'found' for false "
        "e 'violations' estiver vazia, explique de forma simples que não há combinação válida "
        "mantendo todos os valores informados simultaneamente e que pode ser necessário informar "
        "ou ajustar outros dados."
    )

    payload = {
        "mensagem_usuario": user_message,
        "intencao_detectada": intent,
        "entradas_mapeadas": known_inputs,
        "resultado_z3": z3_result,
    }

    response = _generate_with_retry(
        client=genai_client,
        model_name=model_name,
        contents=json.dumps(payload, ensure_ascii=False, indent=2),
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
        ),
    )

    return response.text or "São necessárias mais informações para concluir a análise."
