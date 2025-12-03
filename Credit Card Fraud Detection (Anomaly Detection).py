from sklearn.ensemble import IsolationForest

class FraudDetector:
    def __init__(self, contamination=0.01):
        # Contamination is the expected % of outliers (fraud)
        self.model = IsolationForest(n_estimators=100, contamination=contamination, random_state=42)

    def fit_model(self, X_normal):
        # We train primarily on normal transactions
        self.model.fit(X_normal)

    def detect_fraud(self, X_new):
        # Returns -1 for outlier (fraud) and 1 for inlier (normal)
        predictions = self.model.predict(X_new)
        return ["Fraud" if x == -1 else "Normal" for x in predictions]