from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBRegressor
import pandas as pd


class CarPricePredictor:
    def __init__(self):
        # Define preprocessing for numeric and categorical data
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), ['mileage', 'tax', 'mpg', 'engineSize']),
                ('cat', OneHotEncoder(handle_unknown='ignore'), ['model', 'transmission', 'fuelType'])
            ])

        # Connect preprocessing to the model
        self.model = Pipeline(steps=[
            ('preprocessor', self.preprocessor),
            ('regressor', XGBRegressor(n_estimators=1000, learning_rate=0.05))
        ])

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        print("Model training complete.")

    def predict_price(self, car_features):
        return self.model.predict(car_features)