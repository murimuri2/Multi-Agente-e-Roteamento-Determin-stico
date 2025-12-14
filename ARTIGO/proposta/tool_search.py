# tool_search.py
import requests
from urllib.parse import quote
from bs4 import BeautifulSoup
import json

def search_web(query: str) -> str:
    """
    Realiza uma busca na web usando DuckDuckGo ou extrai conteúdo de uma URL.
    Retorna os resultados formatados ou o texto da página.
    """
    # Verifica se a query é uma URL
    if query.startswith('http') or query.startswith('www'):
        try:
            response = requests.get(query, headers={'User-Agent': 'Mozilla/5.0'})
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'lxml')
            # Extrai o texto e remove excesso de espaços em branco
            text = ' '.join(soup.get_text().split())
            return f"Conteúdo da URL '{query}':\n\n{text[:2000]}..." # Limita o tamanho da resposta
        except requests.exceptions.RequestException as e:
            return f"Erro ao acessar a URL: {e}"

    # Se não for URL, faz a busca no DuckDuckGo
    encoded_query = quote(query)
    url = f"https://html.duckduckgo.com/html/?q={encoded_query}"
    headers = {
        'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/115.0'
    }

    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        return f"Erro na busca: {e}"

    soup = BeautifulSoup(response.text, 'lxml')
    results = soup.find_all('div', class_='result')

    if not results:
        return "Nenhum resultado encontrado."

    # Formata os resultados
    formatted_results = [f"Resultados para '{query}':"]
    for i, result in enumerate(results[:5], 1):
        title_element = result.find('a', class_='result__a')
        snippet_element = result.find('a', class_='result__snippet')
        link_element = result.find('a', class_='result__url')
        
        if title_element and snippet_element and link_element:
            title = title_element.get_text(strip=True)
            snippet = snippet_element.get_text(strip=True)
            link = link_element['href']
            
            formatted_results.append(f"{i}. {title}")
            formatted_results.append(f"   - {snippet}")
            formatted_results.append(f"   Link: {link}\n")

    return "\n".join(formatted_results)

# Mantém a funcionalidade de CLI se executado diretamente
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Uso: python tool_search.py <termo de busca>")
        sys.exit(1)
    
    query = " ".join(sys.argv[1:])
    print(search_web(query))