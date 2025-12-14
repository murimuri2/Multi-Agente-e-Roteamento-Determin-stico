import pandas as pd
import numpy as np
import glob
import re
import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import mean_squared_error, confusion_matrix
from math import pi
from scipy.stats import mannwhitneyu, wilcoxon, ttest_ind

# --- 1. CONFIGURAÇÃO E CONSTANTES ---
sns.set_theme(style="whitegrid")

# Define o diretório raiz como o diretório onde o script está
ROOT_DIR = Path(__file__).parent.resolve()
# Assume que os CSVs estão na mesma pasta que o script
CSV_DIR = ROOT_DIR 
# Cria uma pasta para salvar os gráficos
OUTPUT_DIR = ROOT_DIR / "graficos_output"

# Padrões de arquivo (atualizados para nomes anonimizados)
SISTEMA1_PATTERN = "sistema1_*.csv"  # Antes: lucas1_*.csv
SISTEMA2_PATTERN = "sistema2_*.csv"  # Antes: lucas2_*.csv
GABARITO_PATH = ROOT_DIR / "gabarito.csv"

# Cores (atualizado com novos nomes)
MODEL_COLORS = {
    "Sistema Tradicional": "#1f77b4",      # Antes: Duarte et al. [2]
    "Sistema Otimizado": "#2ca02c"         # Antes: Arquitetura Proposta
}

# Métricas
CORRELATION_METRICS = ['tempo_s', 'tokens_in', 'tokens_out', 'tokens_total', 
                       'flops_estimados', 'custo_requisicao', 'tokens_per_sec']


# --- 2. FUNÇÕES DE CARREGAMENTO E PROCESSAMENTO ---

def normalize_text(text):
    """Normaliza o texto: minúsculas, sem pontuação, sem espaços extras."""
    if not isinstance(text, str):
        return ""
    text = str(text).strip().lower()
    text = re.sub(r'[^\w\s]', '', text) 
    return text

def extract_tool(response_text):
    """Extrai o nome da ferramenta de uma string [Invoca ferramenta NOME]."""
    if not isinstance(response_text, str):
        return None
    match = re.search(r'\[Invoca ferramenta\s*([^\]]*)\]', response_text, re.IGNORECASE)
    if match:
        tool_name = match.group(1).strip().lower()
        if 'clima' in tool_name: return 'clima'
        if 'lembrete_adicionar' in tool_name: return 'lembrete_adicionar'
        if 'lembrete_remover' in tool_name: return 'lembrete_remover'
        if 'lembrete_listar' in tool_name: return 'lembrete_listar'
        if 'busca_web' in tool_name: return 'busca_web'
        return tool_name if tool_name else 'generico'
    return None

def get_detailed_status(response):
    """Classifica uma resposta com uma categoria de erro específica."""
    response_str = str(response).lower()
    if pd.isna(response) or len(response_str.strip()) == 0:
        return 'Error: Empty Response'
    if 'read timed out' in response_str:
        return 'Error: Read timed out'
    if 'expecting value' in response_str:
        return 'Error: Expecting value'
    if 'httpconnectionpool' in response_str:
        return 'Error: HTTPConnectionPool'
    if any(keyword in response_str for keyword in ['erro:', 'error:']):
        return 'Error: Other'
    return 'Success'

def check_tool_accuracy(row):
    """Compara a ferramenta esperada com a invocada."""
    expected = row['tool_expected']
    invoked = row['tool_invoked']
    status = row['status']
    if status == 'error': return 'System Error'
    if pd.isna(expected) and pd.isna(invoked): return 'True Negative'
    if not pd.isna(expected) and not pd.isna(invoked) and expected == invoked: return 'True Positive'
    if pd.isna(expected) and not pd.isna(invoked): return 'False Positive'
    if not pd.isna(expected) and pd.isna(invoked): return 'False Negative'
    if not pd.isna(expected) and not pd.isna(invoked) and expected != invoked: return 'Error: Mismatch'
    return 'Other'

def classify_question(pergunta):
    """Classifica perguntas por tipo para análise de robustez."""
    if not isinstance(pergunta, str):
        return 'Outro'
    pergunta_lower = pergunta.lower()
    if any(word in pergunta_lower for word in ['tempo', 'clima', 'chuva', 'calor', 'frio', 'vent', 'sol', 'chuv']):
        return 'Clima'
    elif any(word in pergunta_lower for word in ['lembr', 'alerta', 'aviso', 'compromisso', 'consulta', 'reunião', 'aniversário']):
        return 'Lembrete'
    elif any(word in pergunta_lower for word in ['busca', 'pesquis', 'google', 'internet', 'procura', 'encontrar']):
        return 'Busca'
    elif any(word in pergunta_lower for word in ['quem', 'o que', 'como funciona', 'explique', 'defin']):
        return 'Informação'
    else:
        return 'Conversa'

def load_test_data(pattern, model_name):
    """Carrega dados, garantindo que todas as colunas de métricas existam."""
    file_list = glob.glob(str(CSV_DIR / pattern))
    df_list = []
    expected_cols = [
        'id', 'pergunta', 'resposta', 'tempo_s', 'tokens_in', 'tokens_out', 
        'tokens_total', 'flops_estimados', 'custo_requisicao'
    ]
    if not file_list:
        print(f"Aviso: Nenhum arquivo encontrado para o padrão: {pattern}")
        return pd.DataFrame()
    for file_path in file_list:
        try:
            df = pd.read_csv(file_path)
            if df.empty:
                print(f"Aviso: Arquivo vazio ignorado: {file_path}")
                continue
            df['model'] = model_name  # Usando os novos nomes
            df['source_file'] = file_path
            for col in expected_cols:
                if col not in df.columns:
                    df[col] = np.nan
            df_list.append(df)
        except pd.errors.EmptyDataError:
            print(f"Aviso: Arquivo vazio ou mal formatado ignorado: {file_path}")
        except Exception as e:
            print(f"Erro ao carregar {file_path}: {e}")
    if not df_list:
        print(f"Aviso: Nenhum dado válido carregado para {model_name}.")
        return pd.DataFrame()
    return pd.concat(df_list, ignore_index=True)

def load_and_process_data(gabarito_df):
    """Função principal para carregar e processar todos os dados."""
    # Atualizado com novos nomes
    df_tradicional = load_test_data(SISTEMA1_PATTERN, 'Sistema Tradicional')
    df_otimizado = load_test_data(SISTEMA2_PATTERN, 'Sistema Otimizado')

    if df_tradicional.empty or df_otimizado.empty:
        print("Erro crítico: Dados de um ou ambos os modelos não puderam ser carregados.")
        return None, None, None, None, None

    # Processamento para ambos os dataframes
    for df in [df_tradicional, df_otimizado]:
        df['status_detailed'] = df['resposta'].apply(get_detailed_status)
        df['status'] = df['status_detailed'].apply(lambda x: 'error' if 'Error:' in x else 'success')
        df['pergunta_norm'] = df['pergunta'].apply(normalize_text)
        df['tool_invoked'] = df['resposta'].apply(extract_tool)
        df['tokens_per_sec'] = df['tokens_out'] / df['tempo_s']
        df['tokens_per_sec'].replace([np.inf, -np.inf], np.nan, inplace=True)
        df['tipo_pergunta'] = df['pergunta'].apply(classify_question)

    # Análise de acurácia (requer gabarito)
    df_tradicional_primeira = df_tradicional.drop_duplicates(subset=['pergunta_norm'])
    df_otimizado_primeira = df_otimizado.drop_duplicates(subset=['pergunta_norm'])
    
    merged_gabarito_tradicional = pd.merge(df_tradicional_primeira, gabarito_df, on='pergunta_norm')
    merged_gabarito_otimizado = pd.merge(df_otimizado_primeira, gabarito_df, on='pergunta_norm')
    
    merged_gabarito_tradicional['tool_accuracy'] = merged_gabarito_tradicional.apply(check_tool_accuracy, axis=1)
    merged_gabarito_otimizado['tool_accuracy'] = merged_gabarito_otimizado.apply(check_tool_accuracy, axis=1)

    # Agregação
    agg_funcs = {
        'tempo_s': ('tempo_s', 'mean'),
        'custo_req': ('custo_requisicao', 'mean'),
        'flops': ('flops_estimados', 'mean'),
        'tokens_out': ('tokens_out', 'mean'),
        'tokens_per_sec': ('tokens_per_sec', 'mean'),
        'error_rate': ('status', lambda x: (x == 'error').mean())
    }
    df_tradicional_agg = df_tradicional.groupby(['id', 'pergunta_norm']).agg(**agg_funcs).add_suffix('_tradicional')
    df_otimizado_agg = df_otimizado.groupby(['id', 'pergunta_norm']).agg(**agg_funcs).add_suffix('_otimizado')

    # Merge para comparação
    merged_df = pd.merge(df_tradicional_agg, df_otimizado_agg, on=['id', 'pergunta_norm'], how='outer')
    merged_success = merged_df[
        (merged_df['error_rate_tradicional'] == 0) & (merged_df['error_rate_otimizado'] == 0)
    ].dropna(subset=[col for col in merged_df.columns if 'tempo_s' in col or 'tokens' in col])

    print("Dados carregados e processados.")
    return df_tradicional, df_otimizado, merged_gabarito_tradicional, merged_gabarito_otimizado, merged_success


# --- 3. FUNÇÕES DE ANÁLISE E TABELAS ---

def create_summary_table(df_tradicional, df_otimizado, merged_gabarito_tradicional, merged_gabarito_otimizado):
    """Cria tabela resumo para o artigo."""
    print("\n" + "="*50)
    print("       Tabela Resumo para Artigo")
    print("="*50)
    try:
        summary_data = {
            'Métrica': ['Tempo Médio (s)', 'Throughput (tokens/s)', 'Custo Médio', 
                       'FLOPs Médios', 'Taxa de Sucesso', 'Acurácia Ferramentas'],
            'Sistema Tradicional': [
                df_tradicional['tempo_s'].mean(),
                df_tradicional['tokens_per_sec'].mean(),
                df_tradicional['custo_requisicao'].mean(),
                df_tradicional['flops_estimados'].mean(),
                (df_tradicional['status'] == 'success').mean(),
                (merged_gabarito_tradicional['tool_accuracy'].isin(['True Positive', 'True Negative'])).mean()
            ],
            'Sistema Otimizado': [
                df_otimizado['tempo_s'].mean(),
                df_otimizado['tokens_per_sec'].mean(),
                df_otimizado['custo_requisicao'].mean(),
                df_otimizado['flops_estimados'].mean(),
                (df_otimizado['status'] == 'success').mean(),
                (merged_gabarito_otimizado['tool_accuracy'].isin(['True Positive', 'True Negative'])).mean()
            ]
        }
        summary_df = pd.DataFrame(summary_data)
        print(summary_df.to_markdown(index=False, floatfmt=".4f"))
        summary_df.to_csv(OUTPUT_DIR / 'tabela_resumo_artigo.csv', index=False)
        print(f"Salvo: {OUTPUT_DIR / 'tabela_resumo_artigo.csv'}")
    except Exception as e:
        print(f"Falha ao gerar Tabela Resumo: {e}")

def run_statistical_analysis(df_tradicional, df_otimizado, merged_success):
    """Roda testes T, Wilcoxon e Mann-Whitney."""
    print("\n" + "="*50)
    print("       Análise Estatística")
    print("="*50)
    
    # Teste T e Mann-Whitney (amostras independentes)
    print("\n--- Testes em Amostras Independentes (Todos os Dados) ---")
    metrics_to_test = ['tempo_s', 'tokens_per_sec', 'custo_requisicao']
    results = []
    for metric in metrics_to_test:
        tradicional_vals = df_tradicional[metric].dropna()
        otimizado_vals = df_otimizado[metric].dropna()
        if tradicional_vals.empty or otimizado_vals.empty: continue
        
        t_stat, p_value = ttest_ind(tradicional_vals, otimizado_vals, equal_var=False)
        mw_stat, mw_p = mannwhitneyu(tradicional_vals, otimizado_vals, alternative='two-sided')
        
        results.append({
            'Métrica': metric,
            'Valor p (t-test)': p_value,
            'Significativo (t-test)': p_value < 0.05,
            'Valor p (Mann-Whitney)': mw_p,
            'Significativo (MW)': mw_p < 0.05
        })
    stats_df = pd.DataFrame(results)
    print(stats_df.to_markdown(floatfmt=".6f", index=False))
    
    # Teste de Wilcoxon (amostras pareadas, apenas sucessos)
    print("\n--- Testes em Amostras Pareadas (Apenas Sucessos Mútuos) ---")
    if len(merged_success) > 1:
        try:
            w_stat, w_p = wilcoxon(merged_success['tempo_s_tradicional'], merged_success['tempo_s_otimizado'])
            print(f"Teste de Wilcoxon (Tempo): p-value={w_p:.6f}")
            w_stat_custo, w_p_custo = wilcoxon(merged_success['custo_req_tradicional'], merged_success['custo_req_otimizado'])
            print(f"Teste de Wilcoxon (Custo): p-value={w_p_custo:.6f}")
        except Exception as e:
            print(f"Falha no teste de Wilcoxon (pode ser normal se N < 20): {e}")
    else:
        print("N < 2 para testes pareados.")

# --- 4. FUNÇÕES DE PLOTAGEM ---

def plot_distribution(merged_success):
    """Gráfico 1: Distribuição dos Tempos (Respostas Válidas)"""
    if merged_success.empty: return
    try:
        plt.figure(figsize=(10, 6))
        sns.histplot(merged_success['tempo_s_tradicional'].dropna(), color=MODEL_COLORS['Sistema Tradicional'], label='Sistema Tradicional', kde=True, alpha=0.7, bins=15)
        sns.histplot(merged_success['tempo_s_otimizado'].dropna(), color=MODEL_COLORS['Sistema Otimizado'], label='Sistema Otimizado', kde=True, alpha=0.7, bins=15)
        plt.legend()
        plt.title('Distribuição dos Tempos de Resposta (Apenas Sucessos)')
        plt.xlabel('Tempo (s)')
        plt.ylabel('Contagem de Perguntas')
        plt.savefig(OUTPUT_DIR / 'distribuicao_tempos.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Salvo: distribuicao_tempos.png")
    except Exception as e:
        print(f"Falha ao gerar 'distribuicao_tempos.png': {e}")

def plot_correlation(merged_success):
    """Gráfico 2: Correlação (Scatter Plot)"""
    if len(merged_success) < 2: return
    try:
        corr, p_corr = stats.pearsonr(merged_success['tempo_s_tradicional'], merged_success['tempo_s_otimizado'])
        plt.figure(figsize=(8, 8))
        sns.regplot(data=merged_success, x='tempo_s_tradicional', y='tempo_s_otimizado', 
                    scatter_kws={'alpha':0.5}, line_kws={'color':'red', 'linestyle':'--'})
        plt.title(f'Correlação de Tempos (Pearson: {corr:.2f}, p-value: {p_corr:.3f})')
        plt.xlabel('Tempo Sistema Tradicional (s)')
        plt.ylabel('Tempo Sistema Otimizado (s)')
        plt.savefig(OUTPUT_DIR / 'correlacao_tempos.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Salvo: correlacao_tempos.png")
    except Exception as e:
        print(f"Falha ao gerar 'correlacao_tempos.png': {e}")

def plot_error_breakdown(df_tradicional, df_otimizado):
    """Gráfico 3: Breakdown de Erros"""
    try:
        error_breakdown_tradicional = df_tradicional['status_detailed'].value_counts()
        error_breakdown_otimizado = df_otimizado['status_detailed'].value_counts()
        error_df = pd.concat([error_breakdown_tradicional.rename('Sistema Tradicional'), error_breakdown_otimizado.rename('Sistema Otimizado')], axis=1).fillna(0).astype(int)
        error_df_melted = error_df.reset_index(names='Tipo de Resposta').melt(id_vars='Tipo de Resposta', var_name='Modelo', value_name='Contagem')
        
        plt.figure(figsize=(12, 7))
        status_order = sorted(error_df_melted['Tipo de Resposta'].unique(), key=lambda x: (x.startswith('Success'), x))
        sns.barplot(data=error_df_melted, y='Tipo de Resposta', x='Contagem', hue='Modelo', 
                    palette=MODEL_COLORS, order=status_order)
        plt.title('Breakdown Detalhado dos Tipos de Resposta')
        plt.xlabel('Contagem Total de Respostas')
        plt.ylabel('')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'breakdown_erros.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Salvo: breakdown_erros.png")
    except Exception as e:
        print(f"Falha ao gerar 'breakdown_erros.png': {e}")

def plot_cost_efficiency(merged_success):
    """Gráfico 4: Métricas de Custo e Eficiência"""
    if merged_success.empty: return
    try:
        metrics_data = {
            'Custo Médio (por Req.)': [merged_success['custo_req_tradicional'].mean(), merged_success['custo_req_otimizado'].mean()],
            'FLOPs Médios (Estimados)': [merged_success['flops_tradicional'].mean(), merged_success['flops_otimizado'].mean()],
            'Verbosidade (Tokens Saída)': [merged_success['tokens_out_tradicional'].mean(), merged_success['tokens_out_otimizado'].mean()],
        }
        metrics_df = pd.DataFrame(metrics_data, index=['Sistema Tradicional', 'Sistema Otimizado']).reset_index().melt(id_vars='index', var_name='Métrica', value_name='Valor')
        metrics_df.rename(columns={'index': 'Modelo'}, inplace=True)
        
        g = sns.catplot(data=metrics_df, x='Métrica', y='Valor', hue='Modelo', kind='bar', 
                        palette=MODEL_COLORS, aspect=1.8, legend=False)
        g.set_axis_labels("", "Valor Médio (em respostas de sucesso)")
        g.set_titles("Comparação de Custo, FLOPs e Verbosidade")
        g.despine(left=True)
        plt.legend(title='Modelo', loc='upper right')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'metricas_custo_eficiencia.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Salvo: metricas_custo_eficiencia.png")
    except Exception as e:
        print(f"Falha ao gerar 'metricas_custo_eficiencia.png': {e}")

def plot_throughput_distribution(merged_success):
    """Gráfico 5: Distribuição de Tokens por Segundo"""
    if merged_success.empty: return
    try:
        plt.figure(figsize=(10, 6))
        sns.histplot(merged_success['tokens_per_sec_tradicional'].dropna(), color=MODEL_COLORS['Sistema Tradicional'], label='Sistema Tradicional', kde=True, alpha=0.7, bins=15)
        sns.histplot(merged_success['tokens_per_sec_otimizado'].dropna(), color=MODEL_COLORS['Sistema Otimizado'], label='Sistema Otimizado', kde=True, alpha=0.7, bins=15)
        plt.legend()
        plt.title('Distribuição de "Throughput" (Tokens por Segundo)')
        plt.xlabel('Tokens / Segundo')
        plt.ylabel('Contagem de Perguntas')
        plt.savefig(OUTPUT_DIR / 'distribuicao_tokens_por_segundo.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Salvo: distribuicao_tokens_por_segundo.png")
    except Exception as e:
        print(f"Falha ao gerar 'distribuicao_tokens_por_segundo.png': {e}")

def plot_tool_accuracy_bars(merged_gabarito_tradicional, merged_gabarito_otimizado):
    """Gráfico 6: Acurácia de Ferramentas (Barras)"""
    try:
        tool_accuracy_tradicional = merged_gabarito_tradicional['tool_accuracy'].value_counts()
        tool_accuracy_otimizado = merged_gabarito_otimizado['tool_accuracy'].value_counts()
        tool_accuracy_df = pd.concat([tool_accuracy_tradicional.rename('Sistema Tradicional'), tool_accuracy_otimizado.rename('Sistema Otimizado')], axis=1).fillna(0).astype(int)
        tool_accuracy_df_melted = tool_accuracy_df.reset_index(names='Resultado').melt(id_vars='Resultado', var_name='Modelo', value_name='Contagem')
        
        plt.figure(figsize=(12, 7))
        category_order = ['True Positive', 'True Negative', 'False Positive', 'False Negative', 'Error: Mismatch', 'System Error']
        sns.barplot(data=tool_accuracy_df_melted, x='Contagem', y='Resultado', hue='Modelo',
                    palette=MODEL_COLORS, order=category_order)
        plt.title('Acurácia de Invocação de Ferramentas')
        plt.xlabel('Contagem de Perguntas')
        plt.ylabel('Resultado da Classificação')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'acuracia_ferramentas_barras.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Salvo: acuracia_ferramentas_barras.png")
    except Exception as e:
        print(f"Falha ao gerar 'acuracia_ferramentas_barras.png': {e}")

def plot_confusion_matrix(merged_gabarito_df, model_name):
    """Gráfico 7: Matriz de Confusão Detalhada"""
    try:
        y_true = []
        y_pred = []
        for _, row in merged_gabarito_df.iterrows():
            if row['tool_accuracy'] not in ['System Error', 'Other']:
                y_true.append(row['tool_expected'] if not pd.isna(row['tool_expected']) else 'none')
                y_pred.append(row['tool_invoked'] if not pd.isna(row['tool_invoked']) else 'none')
        
        if not y_true:
            print(f"Aviso: Sem dados para Matriz de Confusão - {model_name}")
            return
            
        labels = sorted(list(set(y_true + y_pred)))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=labels, yticklabels=labels,
                    cbar_kws={'label': 'Contagem'})
        plt.title(f'Matriz de Confusão - {model_name}\n(Acurácia de Ferramentas)')
        plt.ylabel('Esperado')
        plt.xlabel('Predito')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        filename = f'matriz_confusao_{model_name.lower().replace(" ", "_")}.png'
        plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Salvo: {filename}")
    except Exception as e:
        print(f"Falha ao gerar Matriz de Confusão para {model_name}: {e}")

def plot_correlation_matrix(df, model_name):
    """Gráfico 8: Matriz de Correlação Multivariada"""
    if df.empty: return
    try:
        corr_matrix = df[CORRELATION_METRICS].corr()
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, square=True, fmt='.2f',
                    cbar_kws={'label': 'Coeficiente de Correlação'})
        plt.title(f'Matriz de Correlação - {model_name}')
        plt.tight_layout()
        filename = f'matriz_correlacao_{model_name.lower().replace(" ", "_")}.png'
        plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Salvo: {filename}")
    except Exception as e:
        print(f"Falha ao gerar Matriz de Correlação para {model_name}: {e}")

def plot_temporal_analysis(df_tradicional, df_otimizado):
    """Gráfico 9: Análise Temporal (Tendências)"""
    if df_tradicional.empty or df_otimizado.empty: return
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()

        # Tempo de resposta por ID
        df_tradicional.groupby('id')['tempo_s'].mean().plot(ax=axes[0], alpha=0.7, label='Sistema Tradicional', marker='o', markersize=4)
        df_otimizado.groupby('id')['tempo_s'].mean().plot(ax=axes[0], alpha=0.7, label='Sistema Otimizado', marker='o', markersize=4)
        axes[0].set_title('Tempo de Resposta Médio por ID da Pergunta')
        axes[0].set_xlabel('ID da Pergunta')
        axes[0].set_ylabel('Tempo (s)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Throughput por ID
        df_tradicional.groupby('id')['tokens_per_sec'].mean().plot(ax=axes[1], alpha=0.7, label='Sistema Tradicional', marker='o', markersize=4)
        df_otimizado.groupby('id')['tokens_per_sec'].mean().plot(ax=axes[1], alpha=0.7, label='Sistema Otimizado', marker='o', markersize=4)
        axes[1].set_title('Throughput (Tokens/s) Médio por ID da Pergunta')
        axes[1].set_xlabel('ID da Pergunta')
        axes[1].set_ylabel('Tokens/s')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # Erros Acumulados
        df_tradicional_sorted = df_tradicional.sort_values('id')
        df_otimizado_sorted = df_otimizado.sort_values('id')
        axes[2].plot(df_tradicional_sorted['id'].unique(), df_tradicional_sorted.groupby('id')['status'].apply(lambda x: (x == 'error').sum()).cumsum(), 
                     label='Sistema Tradicional', linewidth=2)
        axes[2].plot(df_otimizado_sorted['id'].unique(), df_otimizado_sorted.groupby('id')['status'].apply(lambda x: (x == 'error').sum()).cumsum(), 
                     label='Sistema Otimizado', linewidth=2)
        axes[2].set_title('Erros Acumulados')
        axes[2].set_xlabel('ID da Pergunta')
        axes[2].set_ylabel('Total de Erros')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        # Custo Acumulado
        axes[3].plot(df_tradicional_sorted['id'].unique(), df_tradicional_sorted.groupby('id')['custo_requisicao'].sum().cumsum(), 
                     label='Sistema Tradicional', linewidth=2)
        axes[3].plot(df_otimizado_sorted['id'].unique(), df_otimizado_sorted.groupby('id')['custo_requisicao'].sum().cumsum(), 
                     label='Sistema Otimizado', linewidth=2)
        axes[3].set_title('Custo Acumulado')
        axes[3].set_xlabel('ID da Pergunta')
        axes[3].set_ylabel('Custo Total ($)')
        axes[3].legend()
        axes[3].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'analise_temporal.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Salvo: analise_temporal.png")
    except Exception as e:
        print(f"Falha ao gerar 'analise_temporal.png': {e}")

def plot_performance_by_type(df_tradicional, df_otimizado):
    """Gráfico 10: Análise de Robustez por Tipo de Pergunta"""
    try:
        # Agrega por tipo de pergunta
        tradicional_perf = df_tradicional.groupby('tipo_pergunta').agg(Sucesso=('status', lambda x: (x == 'success').mean()), Tempo=('tempo_s', 'mean'))
        otimizado_perf = df_otimizado.groupby('tipo_pergunta').agg(Sucesso=('status', lambda x: (x == 'success').mean()), Tempo=('tempo_s', 'mean'))
        
        performance_df = pd.concat({'Sistema Tradicional': tradicional_perf, 'Sistema Otimizado': otimizado_perf}, axis=1).reset_index()
        performance_df.columns = ['Tipo', 'Tradicional_Sucesso', 'Tradicional_Tempo', 'Otimizado_Sucesso', 'Otimizado_Tempo']

        print("\n" + "="*50)
        print("       Desempenho por Tipo de Pergunta")
        print("="*50)
        print(performance_df.to_markdown(floatfmt=".4f", index=False))
        
        # Plot
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Taxa de sucesso por tipo
        performance_df.plot(x='Tipo', y=['Tradicional_Sucesso', 'Otimizado_Sucesso'], 
                                kind='bar', ax=axes[0], color=[MODEL_COLORS['Sistema Tradicional'], MODEL_COLORS['Sistema Otimizado']])
        axes[0].set_title('Taxa de Sucesso por Tipo de Pergunta')
        axes[0].set_ylabel('Taxa de Sucesso (0.0 a 1.0)')
        axes[0].set_xlabel('')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].legend(['Sistema Tradicional', 'Sistema Otimizado'])
        axes[0].grid(True, axis='y', alpha=0.3)
        
        # Tempo médio por tipo
        performance_df.plot(x='Tipo', y=['Tradicional_Tempo', 'Otimizado_Tempo'], 
                                kind='bar', ax=axes[1], color=[MODEL_COLORS['Sistema Tradicional'], MODEL_COLORS['Sistema Otimizado']])
        axes[1].set_title('Tempo Médio por Tipo de Pergunta')
        axes[1].set_ylabel('Tempo (s)')
        axes[1].set_xlabel('')
        axes[1].tick_params(axis='x', rotation=45)
        axes[1].legend(['Sistema Tradicional', 'Sistema Otimizado'])
        axes[1].grid(True, axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'desempenho_por_tipo_pergunta.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Salvo: desempenho_por_tipo_pergunta.png")
    except Exception as e:
        print(f"Falha ao gerar 'desempenho_por_tipo_pergunta.png': {e}")

def plot_radar_chart(df_tradicional, df_otimizado, merged_gabarito_tradicional, merged_gabarito_otimizado):
    """Gráfico 11: Gráfico Radar (Spider Chart)"""
    try:
        metrics = ['Sucesso', 'Velocidade', 'Eficiência (FLOPs)', 'Custo-Benefício', 'Acurácia Ferramentas']
        
        # Normalização (0-1, onde 1 é melhor)
        all_data = pd.concat([df_tradicional, df_otimizado])
        max_time = all_data['tempo_s'].mean() * 2
        max_flops = all_data['flops_estimados'].mean() * 2
        max_custo = all_data['custo_requisicao'].mean() * 2

        # Scores
        tradicional_scores = [
            np.clip((df_tradicional['status'] == 'success').mean(), 0, 1),
            np.clip(1 - (df_tradicional['tempo_s'].mean() / max_time), 0, 1),
            np.clip(1 - (df_tradicional['flops_estimados'].mean() / max_flops), 0, 1),
            np.clip(1 - (df_tradicional['custo_requisicao'].mean() / max_custo), 0, 1),
            np.clip((merged_gabarito_tradicional['tool_accuracy'].isin(['True Positive', 'True Negative'])).mean(), 0, 1)
        ]
        otimizado_scores = [
            np.clip((df_otimizado['status'] == 'success').mean(), 0, 1),
            np.clip(1 - (df_otimizado['tempo_s'].mean() / max_time), 0, 1),
            np.clip(1 - (df_otimizado['flops_estimados'].mean() / max_flops), 0, 1),
            np.clip(1 - (df_otimizado['custo_requisicao'].mean() / max_custo), 0, 1),
            np.clip((merged_gabarito_otimizado['tool_accuracy'].isin(['True Positive', 'True Negative'])).mean(), 0, 1)
        ]
        
        angles = [n / float(len(metrics)) * 2 * pi for n in range(len(metrics))]
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        tradicional_scores += tradicional_scores[:1]
        otimizado_scores += otimizado_scores[:1]
        
        ax.plot(angles, tradicional_scores, 'o-', linewidth=3, label='Sistema Tradicional', color=MODEL_COLORS['Sistema Tradicional'], markersize=8)
        ax.fill(angles, tradicional_scores, alpha=0.25, color=MODEL_COLORS['Sistema Tradicional'])
        ax.plot(angles, otimizado_scores, 'o-', linewidth=3, label='Sistema Otimizado', color=MODEL_COLORS['Sistema Otimizado'], markersize=8)
        ax.fill(angles, otimizado_scores, alpha=0.25, color=MODEL_COLORS['Sistema Otimizado'])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=12)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], color="grey", size=10)
        plt.title('Comparação Radar de Desempenho\n(Normalizado 0-1, Maior é Melhor)', size=14, pad=20)
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'radar_desempenho.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Salvo: radar_desempenho.png")
    except Exception as e:
        print(f"Falha ao gerar 'radar_desempenho.png': {e}")


# --- 5. FUNÇÃO PRINCIPAL (ORQUESTRADOR) ---

def main():
    """Função principal para orquestrar a análise."""
    
    print("Iniciando Análise de Desempenho v4.0 (Arquivo Único)")
    print("="*70)
    
    # Cria a pasta de saída se ela não existir
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Salvando resultados em: {OUTPUT_DIR.resolve()}")
    
    # --- 1. Carregamento e Processamento ---
    print("\n--- 1. Carregando Dados ---")
    try:
        gabarito_df = pd.read_csv(GABARITO_PATH, header=None, names=['pergunta', 'resposta'])
        gabarito_df['pergunta_norm'] = gabarito_df['pergunta'].apply(normalize_text)
        gabarito_df['tool_expected'] = gabarito_df['resposta'].apply(extract_tool)
    except Exception as e:
        print(f"Erro fatal: Não foi possível carregar o 'gabarito.csv'. {e}")
        return

    data = load_and_process_data(gabarito_df)
    if data[0] is None:
        print("Encerramento devido a erro no carregamento de dados.")
        return
    df_tradicional, df_otimizado, gabarito_tradicional, gabarito_otimizado, merged_success = data

    # --- 2. Análise e Tabelas ---
    print("\n--- 2. Gerando Tabelas e Análises Estatísticas ---")
    create_summary_table(df_tradicional, df_otimizado, gabarito_tradicional, gabarito_otimizado)
    run_statistical_analysis(df_tradicional, df_otimizado, merged_success)
    
    # --- 3. Geração de Gráficos ---
    print("\n--- 3. Gerando Gráficos ---")
    # Gráficos básicos
    plot_distribution(merged_success)
    plot_correlation(merged_success)
    plot_error_breakdown(df_tradicional, df_otimizado)
    plot_cost_efficiency(merged_success)
    plot_throughput_distribution(merged_success)
    
    # Gráficos de Acurácia
    plot_tool_accuracy_bars(gabarito_tradicional, gabarito_otimizado)
    plot_confusion_matrix(gabarito_tradicional, "Sistema Tradicional")
    plot_confusion_matrix(gabarito_otimizado, "Sistema Otimizado")
    
    # Gráficos de Análise Avançada
    plot_correlation_matrix(df_tradicional, "Sistema Tradicional")
    plot_correlation_matrix(df_otimizado, "Sistema Otimizado")
    plot_temporal_analysis(df_tradicional, df_otimizado)
    plot_performance_by_type(df_tradicional, df_otimizado)
    plot_radar_chart(df_tradicional, df_otimizado, gabarito_tradicional, gabarito_otimizado)

    print("\n" + "="*70)
    print("🎉 Análise completa concluída! 🎉")
    print(f"Verifique a pasta '{OUTPUT_DIR.name}' para todos os gráficos e tabelas.")
    print("="*70)

# --- 6. PONTO DE ENTRADA ---
if __name__ == "__main__":
    main()
