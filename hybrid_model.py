import numpy as np


class HybridModel:
    """Her hedef özellik için ayrı (en iyi) sklearn modelini tutar.
    predict() -> (n_satir, n_hedef) numpy dizisi, hedef sırası target_columns ile aynı."""

    def __init__(self, target_columns, models):
        self.target_columns = list(target_columns)
        self.models = dict(models)

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.column_stack([self.models[t].predict(X) for t in self.target_columns])
