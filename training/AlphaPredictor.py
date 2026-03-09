import numpy as np
import joblib

class AlphaPredictor:
    """
    Encapsulates loading a trained model + scaler and predicting alpha
    from 4 numerical input features.
    """

    #def __init__(self, model_path="../training/best_model.pkl", scaler_path="../training/scaler.pkl"):
    def __init__(self, model_path="../training/best_model.pkl", scaler_path="../training/scaler.pkl"):
        """
        Load model and scaler from disk.
        """
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)

        # Determine if the model requires scaling
        self.model_name = self.model.__class__.__name__
        self.needs_scaling = self.model_name in ["LinearRegression", "Ridge", "Lasso"]

    def predict(self, eq, epsilon: object, n_users: object, correlation_index: object) -> float:
        """
        Predict the alpha value using 4 input features.
        """
        # Prepare input
        X_new = np.array([[eq, epsilon, n_users, correlation_index]])

        # Apply scaling if needed
        if self.needs_scaling:
            X_new = self.scaler.transform(X_new)

        # Prediction
        prediction = self.model.predict(X_new)[0]

        return float(prediction)


    def predict(self, eq, epsilon: object, n_users: object) -> float:
        """
        Predict the alpha value using 4 input features.
        """
        # Prepare input
        X_new = np.array([[eq, epsilon, n_users]])

        # Apply scaling if needed
        if self.needs_scaling:
            X_new = self.scaler.transform(X_new)

        # Prediction
        prediction = self.model.predict(X_new)[0]

        return float(prediction)