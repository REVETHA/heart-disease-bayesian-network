def predict_heart_disease(inference, evidence):

    result = inference.query(["num"], evidence=evidence)

    prob_no_disease = result.values[0]
    prob_disease = result.values[1]

    return prob_no_disease, prob_disease
