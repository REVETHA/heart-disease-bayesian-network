import pandas as pd
from pgmpy.models import BayesianNetwork
from pgmpy.estimators import BayesianEstimator
from pgmpy.inference import VariableElimination


def build_model(data):

    # Define network structure
    model = BayesianNetwork([
        ("age", "trestbps"),
        ("age", "chol"),
        ("cp", "num"),
        ("exang", "num"),
        ("oldpeak", "num"),
        ("trestbps", "num"),
        ("chol", "num"),
        ("thalch", "num")
    ])

    # Train model using Bayesian Estimation
    model.fit(data, estimator=BayesianEstimator)

    return model


def create_inference(model):
    return VariableElimination(model)