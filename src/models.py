"""Model A (z-score threshold rule) and Model B (Isolation Forest). Both fit on TRAINING NORMAL data only."""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from config import *


class ThresholdRule:
    """Model A. score = largest |z| over the six features, z = (x - train mean) / train std. Flag if score > k."""
    def fit(self, X):
        self.mu_ = X.mean(axis=0).values
        self.sd_ = X.std(axis=0).replace(0, 1).values
        return self

    def score(self, X):
        return np.abs((X.values - self.mu_) / self.sd_).max(axis=1)

    def zscores(self, X):
        return (X.values - self.mu_) / self.sd_


class IsolationForestModel:
    """Model B. Scaler + Isolation Forest in ONE pipeline, fitted on training normal only. Higher score = more unusual."""
    def __init__(self, seed=SEED):
        self.seed = seed

    def fit(self, X):
        self.pipe_ = make_pipeline(StandardScaler(),
                                   IsolationForest(n_estimators=IF_TREES, contamination="auto", random_state=self.seed))
        self.pipe_.fit(X.values)
        return self

    def score(self, X):
        return -self.pipe_.score_samples(X.values)
