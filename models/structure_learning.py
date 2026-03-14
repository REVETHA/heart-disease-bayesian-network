from pgmpy.estimators import HillClimbSearch, BIC


def learn_structure(data):

    # Initialize structure learning
    hc = HillClimbSearch(data)

    # Learn best network structure
    best_model = hc.estimate(scoring_method=BIC(data))

    return best_model
