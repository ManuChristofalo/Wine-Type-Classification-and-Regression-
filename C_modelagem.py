# ===================================== 3. M O D E L A G E M =========================================
# Research: "Analysis: Wine Type Classification Dataset"
# Researchers: Manuele S. Christófalo & Thiago M. Germano
#
# This module is responsible for:
# 1. Feature Engineering on the target: transforming the 0-10 quality scale into categorical bins
#    (Low, Medium, High) for a simplified classification task.
# 2. Splitting the dataset into Training and Testing sets for four distinct tasks:
#    - Task A: Regression on Exact Quality (Continuous 0-10)
#    - Task B: Classification on Exact Quality (Multiclass 3-9)
#    - Task C: Classification on Quality Bins (Low/Medium/High)
#    - Task D: Classification on Wine Type (Red/White)
# 3. Ensuring stratified splits for classification tasks to handle severe class imbalance.
# ====================================================================================================

import pandas as pd
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings('ignore')


def criar_classes_qualidade(df):
    """Agrupa a nota contínua/inteira em 3 categorias (Baixa, Média, Alta)."""
    
    print("\n-- 1. Criando Classes Agrupadas de Qualidade ----------")
    df_targets = df.copy()
    
    bins = [0, 4.5, 6.5, 10]
    labels = ['Baixa', 'Média', 'Alta']
    df_targets['quality_class'] = pd.cut(df_targets['quality'], bins=bins, labels=labels)
    
    return df_targets


def preparar_datasets_tarefas(df_completo, test_size=0.2, random_state=42):
    """Divide os dados para as 4 tarefas específicas do projeto com estratificação."""
    
    print("\n-- 2. Dividindo os Dados para as 4 Tarefas de ML ----------")
    
    # Separando features dos alvos (sabemos que 'type' e 'quality' são as duas últimas colunas)
    alvos_cols = ['type', 'quality', 'quality_class']
    
    # Prepara as classes novas
    df_com_classes = criar_classes_qualidade(df_completo)
    
    features = df_com_classes.drop(columns=alvos_cols)
    targets = df_com_classes[alvos_cols]
    
    datasets_ml = {}
    
    # TAREFA A: Regressão
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        features, targets['quality'], test_size=test_size, random_state=random_state
    )
    datasets_ml['regressao_qualidade'] = (X_train_reg, X_test_reg, y_train_reg, y_test_reg)
    
    # TAREFA B: Classificação Multiclasse (3-9)
    y_clf_orig = targets['quality']
    X_train_co, X_test_co, y_train_co, y_test_co = train_test_split(
        features, y_clf_orig, test_size=test_size, random_state=random_state, stratify=y_clf_orig
    )
    datasets_ml['classificacao_qualidade_exata'] = (X_train_co, X_test_co, y_train_co, y_test_co)

    # TAREFA C: Classificação Bins
    y_clf_bins = targets['quality_class']
    X_train_cb, X_test_cb, y_train_cb, y_test_cb = train_test_split(
        features, y_clf_bins, test_size=test_size, random_state=random_state, stratify=y_clf_bins
    )
    datasets_ml['classificacao_qualidade_bins'] = (X_train_cb, X_test_cb, y_train_cb, y_test_cb)
    
    # TAREFA D: Classificação Binária (Tipo)
    y_clf_type = targets['type']
    X_train_ct, X_test_ct, y_train_ct, y_test_ct = train_test_split(
        features, y_clf_type, test_size=test_size, random_state=random_state, stratify=y_clf_type
    )
    datasets_ml['classificacao_tipo'] = (X_train_ct, X_test_ct, y_train_ct, y_test_ct)
    
    print("Divisões concluídas com sucesso. O dicionário de datasets está pronto.")
    return datasets_ml


# --- MAIN ---------------------------------------------------------------
if __name__ == "__main__":
    print("==================== E T A P A  3:  M O D E L A G E M (PREP) ====================")
    try:
        df_preprocessed = pd.read_csv('wine_preprocessed_pca.csv')
        datasets = preparar_datasets_tarefas(df_preprocessed)
        print("\nEtapa 3 executada com sucesso de forma independente!")

    except FileNotFoundError:
        print("Erro: Arquivo 'wine_preprocessed_pca.csv' não encontrado. Rode a Etapa 2 primeiro.")