import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, fbeta_score
from sklearn.model_selection import train_test_split

# 1. Carregar os dados (quando os arquivos estiverem na mesma pasta)
try:
    X_treino = np.load('X_train.npy')
    X_teste = np.load('X_test.npy')
    y_treino = np.load('y_train.npy')
    y_teste = np.load('y_test.npy')
    nomes_features = np.load('nomes_features.npy', allow_pickle=True)
    print("Arquivos carregados com sucesso!")
except FileNotFoundError:
    print("Aviso: Arquivos .npy não encontrados. Usando dados fictícios apenas para teste do script.")
    # Dados fictícios com proporções parecidas com o artigo
    np.random.seed(42)
    X_treino = np.random.randn(440, 128)
    X_teste = np.random.randn(111, 128)
    # Proporção de óbitos similar ao SaMi-Trop (~24.3% conforme artigo na pág. 4)
    y_treino = np.random.choice([0, 1], size=440, p=[0.75, 0.25])
    y_teste = np.random.choice([0, 1], size=111, p=[0.75, 0.25])
    nomes_features = np.array([f"var_{i}" for i in range(128)])

# --- REMOÇÃO DE VAZAMENTOS (LEAKAGE) E VARIÁVEIS O2 ---
# Ative para remover variáveis vazadas que inflam artificialmente a acurácia para 100%
remover_vazamentos = True

if remover_vazamentos:
    indices_para_remover = []
    for idx, nome in enumerate(nomes_features):
        nome_str = str(nome).lower()
        # Remove marcapassoNovo, DependNOVA e todas as colunas de "Onda 2" (o2_ / O2_)
        if nome in ['marcapassoNovo', 'DependNOVA'] or nome_str.startswith('o2_') or nome_str.startswith('o2'):
            indices_para_remover.append(idx)
    
    colunas_validas = [i for i in range(len(nomes_features)) if i not in indices_para_remover]
    X_treino = X_treino[:, colunas_validas]
    X_teste = X_teste[:, colunas_validas]
    nomes_features = nomes_features[colunas_validas]
    print(f"Vazamentos removidos. Features restantes: {len(nomes_features)}")


# Juntando os dados para poder fazer as 10 divisões estratificadas (igual ao artigo)
X_completo = np.concatenate([X_treino, X_teste], axis=0)
y_completo = np.concatenate([y_treino, y_teste], axis=0)

resultados = []

print("\n--- Tabela 1: Classificador Naive Bayes (Baseline) ---")
cabecalho = f"{'Execução':<10}{'Acc':<8}{'R+':<8}{'P+':<8}{'F1+':<8}{'F2':<8}{'R-':<8}{'P-':<8}{'F1-':<8}{'AUC-ROC':<10}{'Variáveis':<11}{'Instâncias de Treino':<15}"
print(cabecalho)
print("-" * len(cabecalho))

for i in range(10):
    # Divisão estratificada 80/20 variando o random_state de 1 a 10 (conforme tabela do artigo)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_completo, y_completo, 
        test_size=0.2, 
        random_state=i + 1,  # Usando semente de 1 a 10
        stratify=y_completo
    )
    
    # Criando e treinando o Naive Bayes Puro
    modelo = GaussianNB()
    modelo.fit(X_tr, y_tr)
    
    # Predições
    y_pred = modelo.predict(X_te)
    y_prob = modelo.predict_proba(X_te)[:, 1]
    
    # Cálculo das métricas
    acc = accuracy_score(y_te, y_pred)
    
    # Classe 1 (morte/positivo) e Classe 0 (não-morte/negativo)
    prec, rec, f1, _ = precision_recall_fscore_support(y_te, y_pred, average=None, labels=[1, 0], zero_division=0)
    
    r_pos, p_pos, f1_pos = rec[0], prec[0], f1[0]
    r_neg, p_neg, f1_neg = rec[1], prec[1], f1[1]
    
    # F2-score para a classe positiva (morte)
    f2_pos = fbeta_score(y_te, y_pred, beta=2, pos_label=1, zero_division=0)
    
    auc = roc_auc_score(y_te, y_prob)
    
    num_variaveis = X_tr.shape[1]
    num_instancias = X_tr.shape[0]
    
    resultados.append({
        'acc': acc, 'r_pos': r_pos, 'p_pos': p_pos, 'f1_pos': f1_pos, 'f2': f2_pos,
        'r_neg': r_neg, 'p_neg': p_neg, 'f1_neg': f1_neg, 'auc': auc
    })
    
    line = f"{i+1:<10}{acc:.2f}    {r_pos:.2f}    {p_pos:.2f}    {f1_pos:.2f}    {f2_pos:.2f}    {r_neg:.2f}    {p_neg:.2f}    {f1_neg:.2f}    {auc:.2f}      {num_variaveis:<11}{num_instancias:<15}"
    print(line)

# Médias
medias = {k: np.mean([r[k] for r in resultados]) for k in resultados[0].keys()}
print("-" * len(cabecalho))
line_media = f"{'Média':<10}{medias['acc']:.2f}    {medias['r_pos']:.2f}    {medias['p_pos']:.2f}    {medias['f1_pos']:.2f}    {medias['f2']:.2f}    {medias['r_neg']:.2f}    {medias['p_neg']:.2f}    {medias['f1_neg']:.2f}    {medias['auc']:.2f}      {num_variaveis:<11}{num_instancias:<15}"
print(line_media)

