import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, fbeta_score, f1_score
from sklearn.model_selection import train_test_split
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize
import warnings
warnings.filterwarnings("ignore")

# 1. Carregar os dados reais (.npy já processados)
try:
    X_treino = np.load('X_train.npy')
    X_teste = np.load('X_test.npy')
    y_treino = np.load('y_train.npy')
    y_teste = np.load('y_test.npy')
    nomes_features = np.load('nomes_features.npy', allow_pickle=True)
    print("Arquivos do dataset carregados com sucesso!")
except FileNotFoundError:
    print("Erro: Os arquivos .npy do dataset não foram encontrados na pasta.")
    exit(1)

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


# Juntando os dados originais para fazer as 10 divisões correspondentes às sementes
X_completo = np.concatenate([X_treino, X_teste], axis=0)
y_completo = np.concatenate([y_treino, y_teste], axis=0)

# Constantes do GA (definidas no código da Pessoa 1)
P_PENALIDADE = 7.81e-03  # Penalização linear do artigo

# Definição do Problema do Pymoo adaptado para receber os dados do split atual
class ChagasProblem(ElementwiseProblem):
    def __init__(self, X_train_sub, y_train_sub, X_val, y_val, n_vars, n_instances):
        self.X_train_sub = X_train_sub
        self.y_train_sub = y_train_sub
        self.X_val = X_val
        self.y_val = y_val
        self.n_vars = n_vars
        self.n_instances = n_instances
        n_genes = n_vars + n_instances
        super().__init__(n_var=n_genes, n_obj=1, n_constr=0, xl=0.0, xu=1.0)

    def _evaluate(self, x, out, *args, **kwargs):
        var_mask = x[:self.n_vars] > 0.7
        inst_mask = x[self.n_vars:] > 0.5

        if var_mask.sum() == 0 or inst_mask.sum() == 0:
            out["F"] = [0.0]
            return

        X_sel = self.X_train_sub[np.ix_(inst_mask, var_mask)]
        y_sel = self.y_train_sub[inst_mask]

        if len(np.unique(y_sel)) < 2:
            out["F"] = [0.0]
            return

        clf = GaussianNB()
        clf.fit(X_sel, y_sel)

        y_pred = clf.predict(self.X_val[:, var_mask])

        f1_scores = f1_score(self.y_val, y_pred, average=None, zero_division=0)
        f1_0 = f1_scores[0]
        f1_1 = f1_scores[1]

        N = var_mask.sum()
        # Função de aptidão linear (Fitness = F1_0*0.5 + F1_1*0.5 - P*N)
        fitness = (f1_0 * 0.5) + (f1_1 * 0.5) - P_PENALIDADE * N
        
        # O Pymoo minimiza, então retornamos -fitness
        out["F"] = [-fitness]

resultados = []

print("\n--- Iniciando as 10 execuções do GA+NB (Replicação Completa) ---")
print("Processando... Cada uma das 10 otimizações do GA leva cerca de 5-10 segundos.")

cabecalho = f"{'Execução':<10}{'Acc':<8}{'R+':<8}{'P+':<8}{'F1+':<8}{'F2':<8}{'R-':<8}{'P-':<8}{'F1-':<8}{'AUC-ROC':<10}{'Variáveis':<11}{'Instâncias de Treino':<15}"
print("\n" + cabecalho)
print("-" * len(cabecalho))

for i in range(10):
    # 1. Divisão estratificada 80/20 variando o random_state de 1 a 10 (conforme tabela do artigo)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_completo, y_completo, 
        test_size=0.2, 
        random_state=i + 1,  # Usando semente de 1 a 10
        stratify=y_completo
    )
    
    # 2. Divisão interna de validação para o GA otimizar (evitando overfitting no teste)
    X_tr_ga_sub, X_val_ga, y_tr_ga_sub, y_val_ga = train_test_split(
        X_tr, y_tr, 
        test_size=0.2, 
        stratify=y_tr, 
        random_state=42  # Semente interna fixa para consistência
    )
    
    n_vars = X_tr.shape[1]
    n_instances = X_tr_ga_sub.shape[0]
    
    # 3. Rodar a Otimização do GA para o Split Atual
    problem = ChagasProblem(X_tr_ga_sub, y_tr_ga_sub, X_val_ga, y_val_ga, n_vars, n_instances)
    algorithm = GA(pop_size=50)
    
    result = minimize(problem, algorithm, termination=("n_gen", 200), seed=42, verbose=False)
    
    # 4. Extrair melhor máscara
    best_x = result.X
    var_mask_best = best_x[:n_vars] > 0.7
    inst_mask_best = best_x[n_vars:] > 0.5
    
    # 5. Filtrar treino e teste para o Naive Bayes final
    X_tr_ga = X_tr_ga_sub[np.ix_(inst_mask_best, var_mask_best)]
    y_tr_ga = y_tr_ga_sub[inst_mask_best]
    X_te_ga = X_te[:, var_mask_best]
    
    # Treinar modelo final
    modelo = GaussianNB()
    modelo.fit(X_tr_ga, y_tr_ga)
    
    # Predições
    y_pred = modelo.predict(X_te_ga)
    y_prob = modelo.predict_proba(X_te_ga)[:, 1]
    
    # Métricas
    acc = accuracy_score(y_te, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_te, y_pred, average=None, labels=[1, 0], zero_division=0)
    
    r_pos, p_pos, f1_pos = rec[0], prec[0], f1[0]
    r_neg, p_neg, f1_neg = rec[1], prec[1], f1[1]
    
    f2_pos = fbeta_score(y_te, y_pred, beta=2, pos_label=1, zero_division=0)
    auc = roc_auc_score(y_te, y_prob)
    
    num_variaveis = int(var_mask_best.sum())
    num_instancias = int(inst_mask_best.sum())
    
    resultados.append({
        'acc': acc, 'r_pos': r_pos, 'p_pos': p_pos, 'f1_pos': f1_pos, 'f2': f2_pos,
        'r_neg': r_neg, 'p_neg': p_neg, 'f1_neg': f1_neg, 'auc': auc,
        'vars': num_variaveis, 'insts': num_instancias
    })
    
    line = f"{i+1:<10}{acc:.2f}    {r_pos:.2f}    {p_pos:.2f}    {f1_pos:.2f}    {f2_pos:.2f}    {r_neg:.2f}    {p_neg:.2f}    {f1_neg:.2f}    {auc:.2f}      {num_variaveis:<11}{num_instancias:<15}"
    print(line)

# Médias
medias = {k: np.mean([r[k] for r in resultados]) for k in resultados[0].keys()}
print("-" * len(cabecalho))
line_media = f"{'Média':<10}{medias['acc']:.2f}    {medias['r_pos']:.2f}    {medias['p_pos']:.2f}    {medias['f1_pos']:.2f}    {medias['f2']:.2f}    {medias['r_neg']:.2f}    {medias['p_neg']:.2f}    {medias['f1_neg']:.2f}    {medias['auc']:.2f}      {medias['vars']:<11.1f}{medias['insts']:<15.1f}"
print(line_media)
