# lucas_assistant.py
import os
import json
import re
import datetime
import time
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from langchain_ollama import OllamaLLM
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from fastapi import FastAPI
from pydantic import BaseModel

load_dotenv()

# ==============================================================================
# CONFIGURAÇÕES E INICIALIZAÇÃO
# ==============================================================================

BERT_MODEL = "neuralmind/bert-base-portuguese-cased"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "phi3:3.8b-mini-128k-instruct-q4_K_M")

def init_models():
    try:
        tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL, num_labels=2)
        model.config.id2label = {0: "tool", 1: "conversacao"}
        print(f"✓ BERTimbau carregado")
    except:
        tokenizer, model = None, None
    
    try:
        llm = OllamaLLM(model=OLLAMA_MODEL, num_predict=256, verbose=False)
        llm.invoke("teste")
        print(f"✓ Ollama: {OLLAMA_MODEL}")
    except:
        llm = None
    
    return tokenizer, model, llm

bert_tokenizer, bert_model, llm = init_models()

# ==============================================================================
# FERRAMENTAS
# ==============================================================================

from tool_reminder import ToolReminder
import tool_weather
from tool_search import search_web

reminder = ToolReminder()

tools = {
    "Adicionar lembrete": {"func": reminder.add_reminder, "keywords": ["lembrete", "me lembre", "lembrar"]},
    "Listar lembretes": {"func": reminder.list_reminders, "keywords": ["listar lembretes", "meus lembretes"]},
    "Remover lembrete": {"func": reminder.remove_reminder, "keywords": ["remover lembrete", "deletar"]},
    "Obter previsão do tempo": {"func": tool_weather.get_weather, "keywords": ["tempo", "clima", "previsão"]},
    "Buscar na web": {"func": search_web, "keywords": ["quem é", "o que é", "busca", "pesquisa"]}
}

LUCAS_PERSONALITY = """
Você é Lucas, assistente do Laboratório Visão Robótica e Imagem da UFPR.
Você é jovem, amigável e ajuda idosos com clareza e objetividade.
Fale em português simples, sem emojis. Suas respostas serão faladas em voz alta.
"""

# ==============================================================================
# EXTRATORES
# ==============================================================================

class CityExtractor:
    PADRAO = "São Paulo"
    CORRECOES = {"curitba": "Curitiba", "sao paulo": "São Paulo", "rio": "Rio de Janeiro"}
    
    def __init__(self):
        self.regex = [
            re.compile(r'(?:em|na|no)\s+([^\?.,!0-9]+?)(?=\?|hoje|$)', re.I),
            re.compile(r'tempo\s+(?:em|na|no)\s+([^\?.,!0-9]+)', re.I)
        ]
    
    def extrair(self, texto):
        if not texto: return self.PADRAO
        texto = texto.split('\n')[0]
        
        for r in self.regex:
            m = r.search(texto.lower())
            if m:
                cidade = m.group(1).strip().title()
                return self.CORRECOES.get(cidade.lower(), cidade)
        return self.PADRAO

class ReminderParser:
    def __init__(self):
        self.dias = {'hoje': 0, 'amanhã': 1, 'segunda': 0, 'terça': 1, 'quarta': 2, 
                     'quinta': 3, 'sexta': 4, 'sábado': 5, 'domingo': 6}
        self.time_re = re.compile(r'(\d{1,2}):(\d{2})|(\d{1,2})\s*h|às\s+(\d{1,2})', re.I)
    
    def parse(self, texto):
        now = datetime.datetime.now()
        texto = texto.split('\n')[0].lower()
        
        # Data
        target = now + datetime.timedelta(days=1)
        for dia, val in self.dias.items():
            if dia in texto:
                if dia in ['hoje', 'amanhã']:
                    target = now + datetime.timedelta(days=val)
                else:
                    days_ahead = val - now.weekday()
                    if days_ahead <= 0: days_ahead += 7
                    target = now + datetime.timedelta(days=days_ahead)
                break
        
        # Hora
        hour, minute = 9, 0
        m = self.time_re.search(texto)
        if m:
            hour = int(m.group(1) or m.group(3) or m.group(4) or 9)
            minute = int(m.group(2) or 0)
        
        final = target.replace(hour=hour, minute=minute, second=0)
        
        # Descrição
        desc = re.sub(r'(me lembre|lembrete|às|hoje|amanhã|\d{1,2}:\d{2}|\d{1,2}\s*h)', '', texto, flags=re.I)
        desc = re.sub(r'\s+', ' ', desc).strip() or "Lembrete"
        
        return {"description": desc, "date_time": final.strftime("%d/%m/%Y %H:%M")}

city_extractor = CityExtractor()
reminder_parser = ReminderParser()

# ==============================================================================
# CLASSIFICADORES
# ==============================================================================

def classificar_intencao(texto):
    start_time = time.time()
    print(f"\n[00:00:00] Iniciando processamento")
    
    if bert_tokenizer and bert_model:
        try:
            print(f"[00:00:00] BERTimbau Classifier - Analisando intenção")
            inputs = bert_tokenizer(texto, return_tensors="pt", truncation=True, max_length=128)
            with torch.no_grad():
                probs = F.softmax(bert_model(**inputs).logits, dim=1)
                idx = probs.argmax().item()
                confidence = probs[0][idx].item()
                intencao = bert_model.config.id2label[idx]
                bert_time = time.time() - start_time
                print(f"[00:00:{bert_time:.3f}] BERTimbau Classifier - Intenção: {intencao} (confiança: {confidence:.2f})")
                if confidence >= 0.6:
                    return intencao
        except Exception as e:
            print(f"[00:00:{(time.time()-start_time):.3f}] BERTimbau Classifier - Erro: {e}")
            pass
    
    # Fallback
    fallback_time = time.time() - start_time
    print(f"[00:00:{fallback_time:.3f}] BERTimbau Classifier - Usando fallback por keywords")
    keywords = ["tempo", "clima", "lembrete", "busca", "quem é", "o que é"]
    intencao = "tool" if any(k in texto.lower() for k in keywords) else "conversacao"
    print(f"[00:00:{fallback_time:.3f}] BERTimbau Classifier - Intenção fallback: {intencao}")
    return intencao

def identificar_ferramenta(texto):
    start_time = time.time()
    print(f"[00:00:{(time.time()-start_time):.3f}] Keyword Router - Identificando ferramenta")
    texto_l = texto.lower()
    for nome, info in tools.items():
        if any(k in texto_l for k in info["keywords"]):
            router_time = time.time() - start_time
            print(f"[00:00:{router_time:.3f}] Keyword Router - Ferramenta identificada: {nome}")
            return nome
    router_time = time.time() - start_time
    print(f"[00:00:{router_time:.3f}] Keyword Router - Nenhuma ferramenta específica, usando: Buscar na web")
    return "Buscar na web"

# ==============================================================================
# ORQUESTRAÇÃO
# ==============================================================================

def extrair_parametros(texto, tool_name):
    start_time = time.time()
    print(f"[00:00:{(time.time()-start_time):.3f}] Regex Extractor - Extraindo parâmetros para: {tool_name}")
    
    if tool_name == "Obter previsão do tempo":
        cidade = city_extractor.extrair(texto)
        extract_time = time.time() - start_time
        print(f"[00:00:{extract_time:.3f}] Regex Extractor - Cidade extraída: {cidade}")
        return cidade
    elif tool_name == "Adicionar lembrete":
        lembrete = reminder_parser.parse(texto)
        extract_time = time.time() - start_time
        print(f"[00:00:{extract_time:.3f}] Regex Extractor - Lembrete extraído: {lembrete}")
        return json.dumps(lembrete, ensure_ascii=False)
    
    extract_time = time.time() - start_time
    print(f"[00:00:{extract_time:.3f}] Regex Extractor - Parâmetro padrão: texto original")
    return texto

def executar_ferramenta(tool_name, params):
    start_time = time.time()
    print(f"[00:00:{(time.time()-start_time):.3f}] Execute Tool - Executando: {tool_name}")
    
    try:
        func = tools[tool_name]["func"]
        resultado = func.invoke(params) if hasattr(func, 'invoke') else func(params)
        tool_time = time.time() - start_time
        print(f"[00:00:{tool_time:.3f}] Execute Tool - Execução concluída: {tool_name}")
        return resultado
    except Exception as e:
        tool_time = time.time() - start_time
        print(f"[00:00:{tool_time:.3f}] Execute Tool - Erro na execução: {str(e)}")
        return f"Erro: {str(e)}"

def gerar_resposta(user_input, tool_result=None, speaker=""):
    start_time = time.time()
    print(f"[00:00:{(time.time()-start_time):.3f}] LLM Synthesizer - Iniciando geração de resposta")
    
    if not llm:
        print(f"[00:00:{(time.time()-start_time):.3f}] LLM Synthesizer - Sistema indisponível")
        return "Sistema indisponível."
    
    if tool_result:
        prompt = f"{LUCAS_PERSONALITY}\n\nINFORMAÇÃO: {tool_result}\n\n"
        print(f"[00:00:{(time.time()-start_time):.3f}] LLM Synthesizer - Modo: Resposta com informação da ferramenta")
    else:
        prompt = f"{LUCAS_PERSONALITY}\n\n"
        print(f"[00:00:{(time.time()-start_time):.3f}] LLM Synthesizer - Modo: Conversação direta")
    
    prompt += f"{'Usuário ' + speaker + ': ' if speaker else ''}{user_input}\nResposta:"
    
    try:
        resposta = llm.invoke(prompt).strip()
        synth_time = time.time() - start_time
        print(f"[00:00:{synth_time:.3f}] LLM Synthesizer - Resposta gerada com sucesso")
        return resposta
    except Exception as e:
        synth_time = time.time() - start_time
        print(f"[00:00:{synth_time:.3f}] LLM Synthesizer - Erro ao gerar resposta: {e}")
        return "Erro ao processar."

def processar_requisicao(user_input, speaker=""):
    process_start = time.time()
    print(f"\n{'='*60}")
    print(f"PROCESSANDO REQUISIÇÃO - Usuário: {speaker}")
    print(f"Input: {user_input}")
    print(f"{'='*60}")
    
    if not user_input.strip():
        print(f"[00:00:{(time.time()-process_start):.3f}] Processamento - Input vazio")
        return "Olá! Não ouvi nada. Pode repetir?"
    
    # Classificação de intenção
    intencao = classificar_intencao(user_input)
    classification_time = time.time() - process_start
    
    if intencao == "tool":
        print(f"[00:00:{classification_time:.3f}] Roteamento - Encaminhando para ferramenta")
        
        # Identificar ferramenta específica
        tool_name = identificar_ferramenta(user_input)
        identification_time = time.time() - process_start
        
        # Extrair parâmetros
        params = extrair_parametros(user_input, tool_name)
        extraction_time = time.time() - process_start
        
        # Executar ferramenta
        result = executar_ferramenta(tool_name, params)
        execution_time = time.time() - process_start
        
        # Gerar resposta final
        response = gerar_resposta(user_input, result, speaker)
        final_time = time.time() - process_start
        
        print(f"[00:00:{final_time:.3f}] Processamento - CONCLUSÃO (Ferramenta)")
        
    else:
        print(f"[00:00:{classification_time:.3f}] Roteamento - Encaminhando para conversação")
        
        # Gerar resposta direta
        response = gerar_resposta(user_input, None, speaker)
        final_time = time.time() - process_start
        
        print(f"[00:00:{final_time:.3f}] Processamento - CONCLUSÃO (Conversação)")
    
    print(f"{'='*60}")
    print(f"TEMPO TOTAL: {final_time:.3f} segundos")
    print(f"RESPOSTA: {response}")
    print(f"{'='*60}\n")
    
    return response

# ==============================================================================
# API
# ==============================================================================

app = FastAPI()

class AudioRequest(BaseModel):
    user_input: str
    speaker_name: str

@app.post("/processing")
async def process_audio(request: AudioRequest):
    try:
        date = datetime.datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        full_input = f"{request.user_input}\n[Data: {date} | Usuário: {request.speaker_name}]"
        response = processar_requisicao(full_input, request.speaker_name)
        return {"processed_text": response}
    except Exception as e:
        print(f"Erro inesperado na API: {e}")
        return {"processed_text": "Erro inesperado."}

@app.get("/")
async def root():
    return {"message": "Lucas Assistant API - UFPR/VRI"}

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "bert": "ok" if bert_model else "error",
        "llm": OLLAMA_MODEL if llm else "error"
    }

if __name__ == "__main__":
    import uvicorn
    print("=" * 50)
    print("LUCAS - UFPR/VRI")
    print(f"LLM: {OLLAMA_MODEL if llm else 'N/A'}")
    print(f"BERT: {'✓' if bert_model else '✗'}")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8000)
