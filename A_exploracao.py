# ========================================== 1. E X P L O R A C A O ==============================================
# Research: "Analysis: Wine Type Classification Dataset"
# Researcher: Manuele S. Chirstófalo & Thiago M. Germano
#
# This module is responsible for:
# 1. Loading and preprocessing the dataset (checking for missing values, duplicates, and data types).
# 2. Analyzing the distribution of the target variables (type and quality), including proportional distribution.
# 3. Removing extreme outliers using a conservative IQR approach to preserve rare, high/low quality profiles.
# 4. Generating a complete correlation matrix to identify relationships between chemical properties and quality.
# 5. Creating boxplots to visualize the distribution of chemical properties across different qualities.
# ================================================================================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Configurações para os gráficos ------------------------
sns.set_theme(style="whitegrid", palette="muted")
warnings.filterwarnings('ignore')

# Diretório para salvar os gráficos
os.makedirs('graphics', exist_ok=True)
# -------------------------------------------------------


# --- 1. Carregamento e Análise Inicial dos Dados -------------------------------------------------
def carregar_dados(caminho_arquivo):
    """Carrega o dataset e exibe as informações iniciais."""

    print("\n--- 1. Carregando o Dataset ------------------------------")
    df = pd.read_csv(caminho_arquivo)
    
    # Visão geral do dataset
    print(f"Dimensões do dataset: {df.shape[0]} linhas e {df.shape[1]} colunas.\n")
    print("Informações das colunas:")
    print(df.info())
    
    # Checagem de dados ausentes e duplicados
    print("\nValores nulos por coluna:\n", df.isnull().sum()[df.isnull().sum() > 0])
    print(f"Linhas duplicadas: {df.duplicated().sum()}")
    
    # Remover duplicatas se existirem
    df = df.drop_duplicates().reset_index(drop=True)
    print("\nRemovendo possíveis duplicatas...")
    print(f"Dimensões após remover duplicatas: {df.shape[0]} linhas e {df.shape[1]} colunas.")
    return df



# --- 2. Análise da Distribuição das Variáveis Alvo -----------------------------------------------
def analise_distribuicao_alvos(df):
    """Analisa a distribuição das variáveis alvo: 'type' e 'quality', incluindo proporção."""

    print("\n\n--- 2. Analisando Variáveis Alvo ------------------------------")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Distribuição do Tipo de Vinho (Type)
    sns.countplot(data=df, x='type', ax=axes[0], palette=['#800020', '#F3E5AB'])
    axes[0].set_title('Distribuição por Tipo de Vinho')
    axes[0].set_xlabel('Tipo')
    axes[0].set_ylabel('Contagem Absoluta')
    
    # Distribuição da Qualidade (Quality) - Absoluta
    sns.countplot(data=df, x='quality', hue='type', ax=axes[1], palette=['#800020', '#F3E5AB'])
    axes[1].set_title('Distribuição da Nota de Qualidade (Absoluta)')
    axes[1].set_xlabel('Qualidade (0-10)')
    axes[1].set_ylabel('Contagem Absoluta')

    # Distribuição da Qualidade (Quality) - Proporcional: cada qualidade em seu respectivo tipo
    prop_df = df.groupby('type')['quality'].value_counts(normalize=True).rename('proportion').reset_index()
    prop_df['proportion'] *= 100 # Convertendo para porcentagem
    
    sns.barplot(data=prop_df, x='quality', y='proportion', hue='type', ax=axes[2], palette=['#800020', '#F3E5AB'])
    axes[2].set_title('Distribuição da Qualidade (Proporcional ao Tipo)')
    axes[2].set_xlabel('Qualidade (0-10)')
    axes[2].set_ylabel('Proporção (%)')
    
    plt.tight_layout()
    plt.savefig('graphics/01_distribuicao_alvos.png', bbox_inches='tight', dpi=300)
    plt.show()



# --- 3. Remoção Adequada de Outliers (IQR) -------------------------------------------------------
def remover_outliers_iqr(df, fator=2.5):
    """
    Remove outliers utilizando o método do Intervalo Interquartil (IQR).
    Utiliza um fator de 2.5 (em vez do padrão 1.5) para proteger as amostras de qualidades
    extremas (3, 4, 8, 9), cujas características diferem legitimamente da média.
    """
    print("\n--- 3. Remoção de Outliers Extremos ------------------------------")
    df_limpo = df.copy()
    
    # Seleciona apenas as características químicas numéricas (ignora o alvo 'quality' e não numéricos)
    features_quimicas = df_limpo.select_dtypes(include=[np.number]).columns.drop(['quality'], errors='ignore')
    
    # Criação de uma máscara booleana global iniciada como True
    mascara_global = pd.Series(True, index=df_limpo.index)
    
    for col in features_quimicas:
        Q1 = df_limpo[col].quantile(0.25)
        Q3 = df_limpo[col].quantile(0.75)
        IQR = Q3 - Q1
        
        limite_inferior = Q1 - fator * IQR
        limite_superior = Q3 + fator * IQR
        
        # Atualiza a máscara mantendo apenas registros dentro dos limites aceitáveis
        mascara_global = mascara_global & (df_limpo[col] >= limite_inferior) & (df_limpo[col] <= limite_superior)
        
    df_filtrado = df_limpo[mascara_global].reset_index(drop=True)
    total_removidos = df.shape[0] - df_filtrado.shape[0]
    
    print(f"Fator IQR aplicado: {fator}")
    print(f"Registros eliminados (anomalias severas): {total_removidos}")
    print(f"Dimensões finais após a limpeza: {df_filtrado.shape[0]} linhas e {df_filtrado.shape[1]} colunas.")
    
    return df_filtrado



# --- 4. Análise de Correlações (Química vs Química e Química vs Qualidade) -----------------------
def matriz_de_correlacao(df):
    """
    Gera duas visualizações:
    1. Matriz de correlação apenas entre as características químicas.
    2. Gráfico de barras ordenado mostrando a correlação direta com a Qualidade.
    """
    print("\n--- 4. Análise de Correlações ------------------------------")
    
    # Seleciona apenas colunas numéricas
    df_numeric = df.select_dtypes(include=[np.number])
    
    # =====================================================================
    # PARTE A: Matriz entre as Variáveis Químicas (Excluindo a Qualidade)
    # =====================================================================
    features_quimicas = df_numeric.drop(columns=['quality'], errors='ignore')
    corr_quimica = features_quimicas.corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_quimica, annot=True, fmt=".2f", cmap='coolwarm', 
                vmin=-1, vmax=1, square=True, linewidths=.5, cbar_kws={"shrink": .8})
    
    plt.title('Matriz de Correlação: Interações Químicas', fontsize=16)
    plt.savefig('graphics/02A_matriz_quimica.png', bbox_inches='tight', dpi=300)
    plt.show()
    
    # =====================================================================
    # PARTE B: Correlação direta das Variáveis com a Qualidade
    # =====================================================================
    # Calcula a correlação de tudo e isola apenas a coluna 'quality'
    corr_total = df_numeric.corr()
    corr_com_qualidade = corr_total['quality'].drop('quality').sort_values(ascending=False)
    
    plt.figure(figsize=(10, 6))
    
    # Cria uma paleta de cores condicional (verde para positivo, vermelho para negativo)
    cores = ['#2ca02c' if valor > 0 else '#d62728' for valor in corr_com_qualidade.values]
    
    sns.barplot(x=corr_com_qualidade.values, y=corr_com_qualidade.index, palette=cores)
    
    # Ajustes estéticos do gráfico de barras
    plt.axvline(x=0, color='black', linewidth=1)
    plt.title('Impacto das Variáveis na Qualidade do Vinho', fontsize=16)
    plt.xlabel('Coeficiente de Correlação (Pearson)')
    plt.ylabel('Variáveis Químicas')
    plt.xlim(-1, 1) # Mantém a escala de correlação padrão
    
    # Adicionando os rótulos de dados nas barras
    for i, valor in enumerate(corr_com_qualidade.values):
        alinhamento = 'left' if valor > 0 else 'right'
        margem = 0.02 if valor > 0 else -0.02
        plt.text(valor + margem, i, f"{valor:.2f}", va='center', ha=alinhamento, color='black')
        
    plt.savefig('graphics/02B_correlacao_qualidade.png', bbox_inches='tight', dpi=300)
    plt.show()
    
    print("Principais Correlações com a Qualidade:")
    print(corr_com_qualidade.head(3)) # Top 3 positivas
    print(corr_com_qualidade.tail(3)) # Top 3 negativas


# --- 5. Análise de Outliers e Dispersão (Pós-Limpeza) --------------------------------------------
def analise_outliers_boxplots(df):
    """Gera boxplots para visualizar o comportamento das variáveis após tratamento."""

    print("\n--- 5. Análise de Boxplots (Pós-Limpeza) ------------------------------")
    
    features = ['alcohol', 'density', 'pH', 'fixed acidity', 'volatile acidity', 'sulphates']
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    for i, feature in enumerate(features):
        if feature in df.columns:
            # Boxplot relacionando a feature química com a qualidade
            sns.boxplot(data=df, x='quality', y=feature, ax=axes[i], palette='viridis')
            axes[i].set_title(f'{feature.capitalize()} vs Qualidade')
            axes[i].set_xlabel('Qualidade')
            axes[i].set_ylabel(feature)
            
    plt.tight_layout()
    plt.savefig('graphics/03_boxplots_outliers.png', bbox_inches='tight', dpi=300)
    plt.show()



# --- MAIN: Execução do Pipeline da Exploração de Dados -------------------------------------------
if __name__ == "__main__":
    print("========================= E T A P A  1:  E D A ==========================")
    print("Iniciando Pipeline...\n")
    
    # Carregamento e análise da distribuição original do alvo
    df_wine = carregar_dados('wine_quality_merged.csv')
    analise_distribuicao_alvos(df_wine)
    
    # Filtragem de outliers executada estritamente antes dos mapas estatísticos
    df_wine_clean = remover_outliers_iqr(df_wine, fator=2.5)
    
    # Geração dos gráficos com dados limpos
    matriz_de_correlacao(df_wine_clean)
    analise_outliers_boxplots(df_wine_clean)