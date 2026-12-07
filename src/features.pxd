"""Compute tablut heuristics."""

from game_basics import State, Turn, Move, Cell, Masks, DTypes, Consts, Coords
from game_basics cimport State, Move, CELL_T, BOOL_T, COORD_T, HEUR_T

import numpy as np
cimport numpy as np
from collections import deque


cdef class FeatureEvaluator:
    """Abstract class defining the interface of a feature evaluator."""
    cpdef np.ndarray evaluate(self, State state)

cdef class BlackFeatureEvaluator(FeatureEvaluator):
    """Class that takes a State object and evaluates its features for use in black heuristics."""

    cdef public list column_names
    cdef public State state
    cdef np.ndarray white_mask
    cdef BOOL_T[:, :] white_mask_view
    cdef np.ndarray black_mask
    cdef BOOL_T[:, :] black_mask_view
    cdef np.ndarray obstacle_mask
    cdef BOOL_T[:, :] obstacle_mask_view
    cdef COORD_T king_row, king_col

    cdef compute_masks(self)
    cdef compute_king_position(self)
    cdef HEUR_T count_black_surrounding(self, COORD_T row, COORD_T col)
    cdef HEUR_T count_black_surrounding_white(self)
    cdef HEUR_T count_king_escape_paths(self)
    cdef HEUR_T count_king_straight_escape_paths(self)
    cdef HEUR_T count_threats_to_black_at(self, start_row, start_col)
    cdef HEUR_T count_threats_to_black(self)
    cdef HEUR_T count_black_in_rhombus(self)
    cdef HEUR_T count_white_pawns_captured(self)
    cdef HEUR_T count_black_pawns(self)
    cpdef np.ndarray evaluate(self, State state)
    

cdef class WhiteFeatureEvaluator(FeatureEvaluator):
    """Class that takes a State object and evaluates its features for use in white heuristics."""

    cdef public list column_names
    cdef public State state
    cdef np.ndarray white_mask
    cdef BOOL_T[:, :] white_mask_view
    cdef np.ndarray black_mask
    cdef BOOL_T[:, :] black_mask_view
    cdef np.ndarray obstacle_mask
    cdef BOOL_T[:, :] obstacle_mask_view
    cdef COORD_T king_row, king_col

    cdef compute_masks(self)
    cdef compute_king_position(self)
    cdef HEUR_T count_black_surrounding(self, COORD_T row, COORD_T col)
    cdef HEUR_T white_piece_threat_level(self)
    cdef HEUR_T king_escape_safety(self)
    cdef HEUR_T white_pawn_positioning(self)
    cdef HEUR_T king_capture_risk(self)
    cdef HEUR_T king_mobility(self)
    cpdef np.ndarray evaluate(self, State state)


