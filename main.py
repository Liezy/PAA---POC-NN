import numpy as np
from sklearn.metrics import pairwise_distances

def find_poc_nn(S, y):
    """Encontra um par de protótipos POC-NN entre duas classes."""
    classes = np.unique(y)
    S1, S2 = S[y == classes[0]], S[y == classes[1]]

    # Define qual classe é maior para escolher o centro
    if len(S1) >= len(S2):
        xm = np.mean(S1, axis=0)
        xp2 = S2[np.argmin(np.linalg.norm(S2 - xm, axis=1))]
        xp1 = S1[np.argmin(np.linalg.norm(S1 - xp2, axis=1))]
    else:
        xm = np.mean(S2, axis=0)
        xp1 = S1[np.argmin(np.linalg.norm(S1 - xm, axis=1))]
        xp2 = S2[np.argmin(np.linalg.norm(S2 - xp1, axis=1))]

    return xp1, xp2

def selecting_poc_nn(S, y, poc_set=None, a_ratio=0.0):
    """Seleciona os protótipos POC-NN com abordagem divide-and-conquer."""
    if poc_set is None:
        poc_set = []

    xp1, xp2 = find_poc_nn(S, y)
    c = (xp1 + xp2) / 2
    w = xp1 - xp2
    w = w / np.linalg.norm(w)
    b = np.dot(w, c)

    poc_set.append(((xp1, xp2), (w, b)))

    # Divisão dos dados em duas regiões
    projections = np.dot(S, w)
    R1 = S[projections - b >= 0]
    y1 = y[projections - b >= 0]
    R2 = S[projections - b < 0]
    y2 = y[projections - b < 0]

    # Verifica se há erro de classificação
    def has_misclass(X, labels):
        if len(np.unique(labels)) <= 1:
            return False
        preds = []
        for x in X:
            pred = classes[np.sign(np.dot(w, x) - b) >= 0]
            preds.append(pred)
        return np.any(preds != labels)

    # Recursão
    if len(R1) > 0 and len(np.unique(y1)) > 1:
        selecting_poc_nn(R1, y1, poc_set, a_ratio)
    if len(R2) > 0 and len(np.unique(y2)) > 1:
        selecting_poc_nn(R2, y2, poc_set, a_ratio)

    return poc_set

# ---------------------- Exemplo de uso ----------------------
if __name__ == "__main__":
    # Exemplo simples 2D
    np.random.seed(0)
    class1 = np.random.randn(10, 2) + np.array([1, 1])
    class2 = np.random.randn(10, 2) + np.array([5, 5])

    X = np.vstack((class1, class2))
    y = np.array([0]*10 + [1]*10)

    poc_set = selecting_poc_nn(X, y)
    print(f"Número de protótipos selecionados: {len(poc_set)}")
    for i, ((xp1, xp2), (w, b)) in enumerate(poc_set):
        print(f"Protótipo {i+1}: xp1={xp1}, xp2={xp2}")
