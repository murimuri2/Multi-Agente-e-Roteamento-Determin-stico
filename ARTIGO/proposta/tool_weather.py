# tool_weather_hibrido.py (Detalhado na saída, simples no código)
from langchain_core.tools import tool
import os
from dotenv import load_dotenv
import requests
import json
import datetime

load_dotenv()
API_KEY = os.getenv("OPENWEATHER_API")

@tool("Obter previsão do tempo", return_direct=True)
def get_weather(location: str) -> str:
    """Retorna a previsão do tempo detalhada para uma determinada localização."""
    
    location = location.strip('"\'')
    url = f"http://api.openweathermap.org/data/2.5/weather?q={location}&appid={API_KEY}&units=metric&lang=pt_br"

    try:
        response = requests.get(url, timeout=10)

        # Abordagem simplificada: só continua se for 200 OK
        if response.status_code == 200:
            data = response.json()
            
            # Extração dos dados para o formato detalhado
            weather_desc = data["weather"][0]["description"]
            temperature = data["main"]["temp"]
            feels_like = data["main"].get("feels_like", temperature)
            humidity = data["main"].get("humidity", "N/A")
            wind_speed = data["wind"].get("speed", "N/A")
            city_name = data.get("name", location.title())
            country = data.get("sys", {}).get("country", "")
            timestamp = data.get("dt", None)
            
            if timestamp:
                last_update = datetime.datetime.fromtimestamp(timestamp).strftime("%H:%M")
                time_info = f" (atualizado às {last_update}h)"
            else:
                time_info = ""
            
            # Retorno detalhado (da minha versão)
            response_text = (
                f"Previsão do tempo em {city_name}{f', {country}' if country else ''}{time_info}:\n"
                f"• Condição: {weather_desc.capitalize()}\n"
                f"• Temperatura: {temperature}°C (sensação de {feels_like}°C)\n"
                f"• Umidade: {humidity}%\n"
                f"• Vento: {wind_speed} m/s"
            )
            return response_text
        
        else:
            # Erro genérico para qualquer status != 200 (como no seu exemplo)
            return f"Desculpe, não consegui obter a previsão do tempo para '{location}' (Erro: {response.status_code})."

    except Exception as e:
         # Erro genérico para falhas de rede, timeout, JSON, KeyError, etc.
        return f"Ocorreu um erro ao buscar a previsão do tempo: {e}"

# Bloco para testar o script diretamente
if __name__ == "__main__":
    test_cities = ["Curitiba", "São Paulo", "CidadeInexistente123"]
    
    for city in test_cities:
        print(f"\nTestando: {city}")
        print(get_weather(city))
        print("-" * 50)