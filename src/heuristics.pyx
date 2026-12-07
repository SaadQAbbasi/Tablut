"""Heuristics to evaluate tablut State objects."""

from game_basics import Turn, Consts
from game_basics cimport HEUR_T, State
from features import FeatureEvaluator
from features cimport FeatureEvaluator

import numpy as np
cimport numpy as np

cdef class Heuristic:
    """Abstract class defining the interface of a Tablut heuristic."""

    cpdef HEUR_T evaluate(self, State state):
        """Evaluate the given state."""
        pass

# We are not doing this anymore
# cdef class ClassifierFeatureHeuristic(Heuristic):
#     """Static heuristic that computes board features and passes them to a classifier.
    
#     The heuristic computes the probability of winnning for the WHITE PLAYER. Hence, it ranges from 0 to 1.
#     """
#     cdef FeatureEvaluator feature_evaluator
#     cdef object classifier

#     def __init__(self, feature_evaluator, classifier, scaler):
#         self.feature_evaluator = feature_evaluator
#         self.classifier = classifier
#         self.scaler = scaler
    
#     def evaluate(self, state):
#         """Evaluate the given state."""
#         if state.turn == Turn.WHITEWIN:
#             return 1
#         elif state.turn == Turn.DRAW:
#             return 0.5
#         elif state.turn == Turn.BLACKWIN:
#             return 0
#         else:
#             features = self.feature_evaluator.evaluate(state)
#             features = self.scaler.transform(features)
#             pred = self.classifier.predict_proba(features)[0,1]
#             return pred


cdef class FeatureHeuristic(Heuristic):
    """Static heuristic that computes board features and passes them to a classifier.
    
    Lower values of this heuristic represent an advantage for BLACK. Higher values ad avantage for WHITE.
    """

    def __init__(self, FeatureEvaluator feature_evaluator, np.ndarray weights):
        self.feature_evaluator = feature_evaluator
        self.weights = weights
    
    cpdef HEUR_T evaluate(self, State state):
        """Evaluate the given state."""
        cdef np.ndarray features

        if state.turn == Turn.WHITEWIN:
            return Consts.INF
        elif state.turn == Turn.DRAW:
            return 0
        elif state.turn == Turn.BLACKWIN:
            return -Consts.INF
        else:
            features = self.feature_evaluator.evaluate(state)
            return <HEUR_T> (self.weights @ features.T).item()