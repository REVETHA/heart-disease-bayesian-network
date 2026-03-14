from utils.preprocessing import load_and_clean_data
from models.structure_learning import learn_structure

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import BayesianEstimator
from pgmpy.inference import VariableElimination
from models.predict import predict_heart_disease
from utils.visualize_network import visualize_network


# Load data
data = load_and_clean_data("data/heart.csv")

# Learn structure
dag = learn_structure(data)

print("\nLearned Network Structure:")
print(dag.edges())

# Convert DAG → Bayesian Network
model = DiscreteBayesianNetwork(dag.edges())

# Train probability tables
model.fit(data, estimator=BayesianEstimator)
visualize_network(model)


# Create inference engine
inference = VariableElimination(model)

print("\nModel successfully trained!")

# Example patient
evidence = {
    "cp": "asymptomatic",
    "exang": True,
    "trestbps": "high",
    "chol": "high",
    "thalch": "low",
    "oldpeak": "high"
}


# Predict
p0, p1 = predict_heart_disease(inference, evidence)

print("\nPrediction Result")
print("Probability of NO heart disease:", p0)
print("Probability of heart disease:", p1)

