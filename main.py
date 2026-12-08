from __future__ import annotations

import argparse
from typing import Any

import joblib

from llm_interface import (
    IntentType,
    extract_intent_and_inputs,
    format_z3_response,
    get_genai_client,
)
from tree_to_z3 import BUNDLE_PATH
from z3_queries import (
    check_completeness_and_decision,
    find_counterfactual_to_approve,
    optimize_max_loan_amount,
    validate_known_inputs,
)
from pathlib import Path
from train_tree import train_and_save_bundle


def ensure_bundle(bundle_path: Path) -> dict[str, Any]:
    if not bundle_path.exists():
        print(f"Bundle não encontrado em {bundle_path}. Treinando árvore automaticamente...")
        train_and_save_bundle(output_path=bundle_path)
    return joblib.load(bundle_path)

def run_z3_for_intent(
    bundle: dict[str, Any],
    intent: IntentType,
    known_inputs: dict[str, Any],
) -> dict[str, Any]:
    if intent == "counterfactual":
        return find_counterfactual_to_approve(bundle, known_inputs)

    validation = validate_known_inputs(bundle, known_inputs)
    if not validation["valid"]:
        return {
            "valid": False,
            "reason": "Entrada inválida ou inconsistente.",
            "violations": validation["violations"],
        }

    if intent == "optimize_loan_amount":
        return optimize_max_loan_amount(bundle, known_inputs)

    # Tanto 'risk_check' quanto 'completeness' avaliam completude e decidibilidade via Z3
    result = check_completeness_and_decision(bundle, known_inputs)
    result["valid"] = True
    result["requested_intent"] = intent
    return result


def handle_turn(
    user_message: str,
    bundle: dict[str, Any],
    client: Any,
    verbose: bool = False,
) -> str:
    category_mappings = bundle.get("category_mappings", {})
    intent, known_inputs, _ = extract_intent_and_inputs(
        user_message=user_message,
        category_mappings=category_mappings,
        client=client,
    )
    z3_result = run_z3_for_intent(bundle=bundle, intent=intent, known_inputs=known_inputs)

    if verbose:
        print(f"\n[debug] intenção: {intent}")
        print(f"[debug] entradas mapeadas: {known_inputs}")
        print(f"[debug] resultado z3: {z3_result}")

    return format_z3_response(
        user_message=user_message,
        intent=intent,
        known_inputs=known_inputs,
        z3_result=z3_result,
        client=client,
    )
def _is_noise_input(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    # Sequências de escape ANSI ou representação visível de setas (^[[A, ^[[B, etc.)
    if cleaned.startswith(("\x1b", "^[[", "[A", "[B", "[C", "[D")):
        return True
    return False

def interactive_loop(bundle: dict[str, Any], client: Any, verbose: bool = False) -> None:
    print("Assistente de Análise de Crédito (Árvore de Decisão + Z3 + Gemini)")
    print("Digite sua consulta em português ou 'sair' para encerrar.\n")

    while True:
        try:
            user_message = input("Você> ")
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrando.")
            break

        if _is_noise_input(user_message):
            continue
        user_message = user_message.strip()
        if user_message.lower() in {"sair", "exit", "quit"}:
            print("Encerrando.")
            break

        try:
            reply = handle_turn(
                user_message=user_message,
                bundle=bundle,
                client=client,
                verbose=verbose,
            )
            print(f"\nAssistente> {reply}\n")
        except Exception as exc:
            print(f"\n[erro] Falha ao processar a mensagem: {exc}\n")


def run_sample_suite(bundle: dict[str, Any], client: Any, verbose: bool = False) -> None:
    samples = [
        "Tenho 29 anos, ganho 70000 por ano, moro de aluguel, sem inadimplência e quero um empréstimo de 10000.",
        "Quero pedir 20000 de empréstimo, mas ainda não falei minha renda. Já dá para saber se aprova ou se faltam dados?",
        "Meu empréstimo foi negado com renda de 22000, empréstimo de 14000 e morando de aluguel. O que precisaria mudar para aprovar?",
        "Ganhando 85000 por ano e sem histórico de inadimplência, qual o valor máximo de empréstimo que consigo aprovar?",
    ]
    for idx, msg in enumerate(samples, start=1):
        print(f"--- Cenário {idx} ---")
        print(f"Usuário: {msg}")
        reply = handle_turn(user_message=msg, bundle=bundle, client=client, verbose=verbose)
        print(f"Assistente: {reply}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interface conversacional de análise de crédito com Z3 e Gemini.")
    parser.add_argument(
        "--bundle",
        type=str,
        default=str(BUNDLE_PATH),
        help="Caminho para o arquivo decision_tree_bundle.joblib",
    )
    parser.add_argument(
        "--samples",
        action="store_true",
        help="Executa uma bateria inicial de exemplos cobrindo os cenários do trabalho.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Exibe intenção detectada, entradas mapeadas e saída bruta do Z3.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = ensure_bundle(Path(args.bundle))
    client = get_genai_client()

    if args.samples:
        run_sample_suite(bundle=bundle, client=client, verbose=args.verbose)
    else:
        interactive_loop(bundle=bundle, client=client, verbose=args.verbose)


if __name__ == "__main__":
    main()
