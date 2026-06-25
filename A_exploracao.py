# ========================================== 1. E X P L O R A C A O ==============================================
# Research: "Analysis: Wine Type Classification Dataset"
# Researcher: Manuele S. Chirstófalo & Thiago M. Germano
#
# This module is responsible for:
# 1. Loading and preprocessing the dataset (checking for missing values, duplicates, and data types).
# 2. Analyzing the distribution of the target variables (type and quality), including proportional distribution.
# 3. Generating a complete correlation matrix to identify relationships between chemical properties and quality.
# 4. Creating boxplots to visualize the distribution of chemical properties across different qualities.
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
    df=pd.read_csv(caminho_arquivo)
    
    # Visão geral do dataset
    print(f"Dimensões do dataset: {df.shape[0]} linhas e {df.shape[1]} colunas.\n")
    print("Informações das colunas:")
    print(df.info())
    
    # Checagem de dados ausentes e duplicados
    print("\nValores nulos por coluna:\n", df.isnull().sum()[df.isnull().sum() > 0])
    print(f"Linhas duplicadas: {df.duplicated().sum()}")
    
    # Remover duplicatas se existirem
    df=df.drop_duplicates().reset_index(drop=True)
    print("\nRemovendo possíveis duplicatas...")
    print(f"Dimensões após remover duplicatas: {df.shape[0]} linhas e {df.shape[1]} colunas.")
    return df



# --- 2. Análise da Distribuição das Variáveis Alvo -----------------------------------------------
def analise_distribuicao_alvos(df):
    """Analisa a distribuição das variáveis alvo: 'type' e 'quality', incluindo proporção."""

    print("\n\n--- 2. Analisando Variáveis Alvo ------------------------------")
    
    fig, axes=plt.subplots(1, 3, figsize=(18, 5))
    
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
    prop_df=df.groupby('type')['quality'].value_counts(normalize=True).rename('proportion').reset_index()
    prop_df['proportion'] *= 100 # Convertendo para porcentagem
    
    sns.barplot(data=prop_df, x='quality', y='proportion', hue='type', ax=axes[2], palette=['#800020', '#F3E5AB'])
    axes[2].set_title('Distribuição da Qualidade (Proporcional ao Tipo)')
    axes[2].set_xlabel('Qualidade (0-10)')
    axes[2].set_ylabel('Proporção (%)')
    
    plt.tight_layout()
    plt.savefig('graphics/01_distribuicao_alvos.png', bbox_inches='tight', dpi=300)
    plt.show()


    
# --- 3. Matriz de Correlação ---------------------------------------------------------------------
def matriz_de_correlacao(df):
    """Gera a matriz de correlação completa para as variáveis numéricas."""

    print("\n--- 3. Matriz de Correlação ------------------------------")
    
    plt.figure(figsize=(12, 10))

    # Seleciona apenas colunas numéricas
    df_numeric=df.select_dtypes(include=[np.number])
    corr=df_numeric.corr()
    
    # Matriz de correlação
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', 
                vmin=-1, vmax=1, square=True, linewidths=.5, cbar_kws={"shrink": .8})
    
    # Plot do gráfico e salvamento
    plt.title('Matriz de Correlação das Variáveis Químicas', fontsize=16)
    plt.savefig('graphics/02_matriz_correlacao.png', bbox_inches='tight', dpi=300)
    plt.show()
    
    # Destacando as correlações mais fortes (positivas e negativas)
    print("Principais Correlações com a Qualidade:")
    print(corr['quality'].sort_values(ascending=False)[1:4]) # Top 3 positivas
    print(corr['quality'].sort_values(ascending=True)[:3])   # Top 3 negativas



# --- 4. Análise de Outliers e Dispersão ----------------------------------------------------------
def analise_outliers_boxplots(df):
    """Gera boxplots para identificar outliers e entender a dispersão por qualidade."""

    print("\n--- 4. Análise de Boxplots (Dispersão e Outliers) ------------------------------")
    
    features=['alcohol', 'density', 'pH', 'fixed acidity', 'volatile acidity', 'sulphates']
    
    fig, axes=plt.subplots(2, 3, figsize=(18, 10))
    axes=axes.flatten()
    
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
    
    df_wine=carregar_dados('wine_quality_merged.csv')
    analise_distribuicao_alvos(df_wine)
    matriz_de_correlacao(df_wine)
    analise_outliers_boxplots(df_wine)