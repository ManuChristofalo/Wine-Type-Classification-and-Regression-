# ===================================== 4. M A C H I N E   L E A R N I N G =====================================
# Research: "Analysis: Wine Type Classification Dataset"
# Researchers: Manuele S. Christófalo & Thiago M. Germano
#
# This module is responsible for:
# 1. Training 3 Regressors for Exact Quality (Task A).
# 2. Training 3 Classifiers for Exact Quality, Binned Quality, and Wine Type (Tasks B, C, D).
# 3. Evaluating models using MAE, RMSE, R^2 (Regression) and Accuracy, F1-Macro, Confusion Matrix (Classification).
# 4. Generating and saving Confusion Matrix heatmaps.
# ==============================================================================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Algoritmos
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from xgboost import XGBRegressor, XGBClassifier

# Métricas
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, f1_score, confusion_matrix)
from sklearn.preprocessing import LabelEncoder

# Importa a função geradora da Etapa 3
from C_modelagem import preparar_datasets_tarefas

sns.set_theme(style="whitegrid")
warnings.filterwarnings('ignore')
os.makedirs('graphics/confusion_matrices', exist_ok=True)

# --- Funções de Plotting e Visualização -----------------------------------------------
def avaliar_regressao(y_true, y_pred, modelo_nome, tarefa_nome):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"\n[{tarefa_nome}] Modelo: {modelo_nome}")
    print(f"  - MAE:  {mae:.4f} | RMSE: {rmse:.4f} | R²: {r2:.4f}")

def plotar_matriz_confusao(y_true, y_pred, labels, modelo_nome, tarefa_nome):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(f'Matriz de Confusão: {modelo_nome} ({tarefa_nome})')
    plt.ylabel('Verdadeiro')
    plt.xlabel('Previsto')
    
    filename = f"graphics/confusion_matrices/CM_{tarefa_nome.replace(' ', '_')}_{modelo_nome.replace(' ', '_')}.png"
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    plt.close()


# --- Funções de Avaliação ---------------------------------------------------------
def avaliar_classificacao(y_true, y_pred, modelo_nome, tarefa_nome, le=None):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')
    print(f"\n[{tarefa_nome}] Modelo: {modelo_nome}")
    print(f"  - Acurácia: {acc:.4f} | F1-Macro: {f1:.4f}")
    
    labels = le.classes_ if le else np.unique(y_true)
    plotar_matriz_confusao(y_true, y_pred, labels, modelo_nome, tarefa_nome)


# --- Função Principal do Pipeline de ML -----------------------------------------------
def executar_pipeline_ml(dados_particionados):
    """Itera sobre as 4 tarefas treinando e avaliando os modelos."""

    print("\n================ ETAPA 4: MACHINE LEARNING ================\n")

    # === TAREFA A: Regressão ===
    print("--- TAREFA A: REGRESSÃO DA QUALIDADE ---")
    X_train, X_test, y_train, y_test = dados_particionados['regressao_qualidade']
    
    # Instanciamos os regressores específicos para a Tarefa A
    regressores = {
        'Random Forest': RandomForestRegressor(random_state=42),
        'XGBoost': XGBRegressor(random_state=42, objective='reg:squarederror'),
        'SVR': SVR()
    }
    
    for nome, modelo in regressores.items():
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)
        avaliar_regressao(y_test, y_pred, nome, "Regressão")

    # === TAREFAS B, C, D: Classificação ===
    tarefas_classificacao = [
        ('classificacao_qualidade_exata', 'Classificação Multiclasse (3-9)'),
        ('classificacao_qualidade_bins', 'Classificação Bins (Baixa Média Alta)'),
        ('classificacao_tipo', 'Classificação Tipo (Tinto Branco)')
    ]

    for chave_dataset, nome_tarefa in tarefas_classificacao:
        print(f"\n--- TAREFA: {nome_tarefa.upper()} ---")
        X_train, X_test, y_train, y_test = dados_particionados[chave_dataset]
        
        le = LabelEncoder()
        y_train_enc = le.fit_transform(y_train)
        y_test_enc = le.transform(y_test)
        
        # Instanciar os classificadores DENTRO do loop garante que o XGBoost não reutilize o modelo treinado anteriormente
        classificadores = {
            'Random Forest': RandomForestClassifier(random_state=42),
            'XGBoost': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss'),
            'SVC': SVC(random_state=42)
        }
        
        for nome, modelo in classificadores.items():
            modelo.fit(X_train, y_train_enc)
            y_pred_enc = modelo.predict(X_test)
            avaliar_classificacao(y_test_enc, y_pred_enc, nome, nome_tarefa, le)


# --- MAIN ---------------------------------------------------------------
if __name__ == "__main__":
    try:
        # Carrega o CSV gerado na Etapa 2
        df_preprocessed = pd.read_csv('wine_preprocessed_pca.csv')
        
        # Chama a função da Etapa 3 para gerar os datasets
        datasets_prontos = preparar_datasets_tarefas(df_preprocessed)
        
        # Executa o ML
        executar_pipeline_ml(datasets_prontos)
        
    except FileNotFoundError:
        print("Erro: Arquivo 'wine_preprocessed_pca.csv' não encontrado. Certifique-se de ter rodado a Etapa 2.")