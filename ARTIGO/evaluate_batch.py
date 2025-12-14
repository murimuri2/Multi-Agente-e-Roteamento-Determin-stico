import csv
import os
import sys
import time
import requests
import subprocess
import importlib.util
from pathlib import Path
from contextlib import contextmanager

ROOT_DIR = Path(__file__).parent.resolve()

SISTEMA1_DIR = ROOT_DIR / "sistema1" / "ros2_ws"
SISTEMA1_SCRIPT = SISTEMA1_DIR / "server.py"
SISTEMA1_URL = "http://127.0.0.1:8080/processing"
SISTEMA1_HEALTH_URL = "http://127.0.0.1:8080/health"

SISTEMA2_DIR = ROOT_DIR / "sistema2"
SISTEMA2_MODULE_NAME = "server_refactored_anon"
SISTEMA2_MODULE_PATH = SISTEMA2_DIR / f"{SISTEMA2_MODULE_NAME}.py"

DATASET_DIR = ROOT_DIR / "dataset"
RESULTS_DIR = ROOT_DIR / "resultados"

GABARITO_PATH = ROOT_DIR / "gabarito.csv"

FLOPS_PER_TOKEN = 5e9
AWS_COST_PER_1K_TOKENS = 0.0004
AWS_COST_PER_SECOND = 0.0002


def load_questions(dataset_dir):
    if not dataset_dir.is_dir():
        print(f"Erro: Pasta de dataset não encontrada em {dataset_dir}")
        return []

    perguntas = []
    files = sorted(
        dataset_dir.glob("*.csv"),
        key=lambda p: int(''.join(filter(str.isdigit, p.name)) or 0)
    )

    for path in files:
        if path.name == "gabarito.csv":
            continue

        try:
            with open(path, 'r', encoding='utf-8') as f:
                for linha in csv.reader(f):
                    if linha and linha[0].strip():
                        perguntas.append(linha[0].strip())
        except Exception as e:
            print(f"Erro ao ler {path.name}: {e}")

    print(f"Total de {len(perguntas)} perguntas carregadas.")
    return perguntas


def load_gabarito(gabarito_path):
    if not gabarito_path.is_file():
        print("Gabarito não encontrado. Testes sem taxa de acerto.")
        return {}

    gabarito = {}
    try:
        with open(gabarito_path, "r", encoding="utf-8") as f:
            for pergunta, resposta in csv.reader(f):
                gabarito[pergunta.strip()] = resposta.strip()
    except Exception as e:
        print(f"Erro ao carregar gabarito: {e}")
        return {}

    print("Gabarito carregado com sucesso.")
    return gabarito


def save_results(filename, results):
    RESULTS_DIR.mkdir(exist_ok=True)
    filepath = RESULTS_DIR / filename

    fieldnames = [
        "id", "pergunta", "resposta", "tempo_s", "tempo_formatado",
        "tokens_in", "tokens_out", "tokens_total",
        "flops_estimados", "acerto", "custo_requisicao"
    ]

    try:
        with open(filepath, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print(f"Resultados salvos em: {filepath}")
    except Exception as e:
        print(f"Erro ao salvar arquivo: {e}")


@contextmanager
def run_sistema1_server(script_path, health_url):
    print(f"Iniciando Sistema1: {script_path}")
    process = subprocess.Popen([sys.executable, str(script_path)])

    for _ in range(60):
        try:
            r = requests.get(health_url, timeout=1)
            if r.status_code == 200:
                print("Sistema1 online.")
                break
        except:
            pass
        time.sleep(1)
    else:
        raise RuntimeError("Sistema1 não respondeu ao healthcheck.")

    try:
        yield
    finally:
        print("Encerrando Sistema1...")
        process.terminate()
        process.wait()
        print("Sistema1 finalizado.")


def run_test_battery(questions, test_name, test_function, gabarito=None):
    print(f"\n--- Testando {test_name} ---")
    results = []

    for i, pergunta in enumerate(questions, 1):
        print(f"{test_name}: {i}/{len(questions)}")

        start_time = time.monotonic()

        try:
            resposta_texto = test_function(pergunta)
        except Exception as e:
            resposta_texto = f"ERRO: {e}"

        tempo = time.monotonic() - start_time

        minutos = int(tempo // 60)
        segundos = int(tempo % 60)
        millis = int((tempo * 1000) % 1000)
        tempo_formatado = f"{minutos:02}:{segundos:02}.{millis:03}"

        tokens_in = len(pergunta.split())
        tokens_out = len(str(resposta_texto).split())
        total_tokens = tokens_in + tokens_out

        flops = total_tokens * FLOPS_PER_TOKEN

        acerto = 0
        if gabarito and pergunta in gabarito:
            acerto = int(
                resposta_texto.strip().lower() ==
                gabarito[pergunta].lower().strip()
            )

        cost = (
            (total_tokens / 1000) * AWS_COST_PER_1K_TOKENS +
            tempo * AWS_COST_PER_SECOND
        )

        results.append({
            "id": i,
            "pergunta": pergunta,
            "resposta": resposta_texto,
            "tempo_s": round(tempo, 3),
            "tempo_formatado": tempo_formatado,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "tokens_total": total_tokens,
            "flops_estimados": int(flops),
            "acerto": acerto,
            "custo_requisicao": round(cost, 8)
        })

        time.sleep(0.2)

    tempo_total = sum(r["tempo_s"] for r in results)
    throughput = len(results) / tempo_total if tempo_total > 0 else 0

    print(f"Throughput médio: {throughput:.2f} req/s")

    return results


def get_sistema2_function(module_path, module_name):
    if not module_path.is_file():
        print("Sistema2 não encontrado.")
        return None

    module_dir = str(module_path.parent)
    sys.path.insert(0, module_dir)

    try:
        spec = importlib.util.spec_from_file_location(module_name, str(module_path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return getattr(module, "processar_requisicao")
    except Exception as e:
        print(f"Erro ao carregar Sistema2: {e}")
        return None
    finally:
        sys.path.pop(0)


def main():
    print("Iniciando testes.")

    questions = load_questions(DATASET_DIR)
    gabarito = load_gabarito(GABARITO_PATH)

    try:
        with run_sistema1_server(SISTEMA1_SCRIPT, SISTEMA1_HEALTH_URL):
            def sistema1_test_func(q):
                r = requests.post(
                    SISTEMA1_URL,
                    json={"user_input": q, "speaker_name": "Avaliador"},
                    timeout=300
                )
                if r.status_code == 200:
                    return r.json().get("processed_text", "")
                return f"ERRO HTTP {r.status_code}"

            results_s1 = run_test_battery(questions, "Sistema1", sistema1_test_func, gabarito)
            save_results("sistema1_respostas.csv", results_s1)

    except Exception as e:
        print(f"Erro no Sistema1: {e}")

    try:
        f_s2 = get_sistema2_function(SISTEMA2_MODULE_PATH, SISTEMA2_MODULE_NAME)
        if f_s2:
            def sistema2_test_func(q):
                return f_s2(user_input=q, speaker="Avaliador")

            results_s2 = run_test_battery(questions, "Sistema2", sistema2_test_func, gabarito)
            save_results("sistema2_respostas.csv", results_s2)

    except Exception as e:
        print(f"Erro no Sistema2: {e}")

    print("Bateria de testes concluída.")


if __name__ == "__main__":
    main()
