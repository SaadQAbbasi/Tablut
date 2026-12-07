"""Compute and simulate legal moves given a state."""

from game_basics import State, Turn, Move, Cell, Masks, DTypes, Consts
from game_basics cimport State, Move, CELL_T, BOOL_T, COORD_T

import numpy as np
cimport numpy as np

cdef class LegalMoveGenerator:
    """Given a State object, compute all legal moves."""
    cdef State state 

    cdef np.ndarray white_mask
    cdef np.ndarray black_mask
    cdef np.ndarray nonempty_mask
    cdef np.ndarray king_mask
    #cdef BOOL_T[:, :] white_mask_view
    #cdef BOOL_T[:, :] black_mask_view
    #cdef BOOL_T[:, :] nonempty_mask_view
    #cdef BOOL_T[:, :] king_mask_view

    cdef compute_masks(self)
    cdef list compute_pieces(self)
    cdef tuple compute_next_state(self, COORD_T start_row, COORD_T start_col, COORD_T end_row, COORD_T end_col)
    cdef list compute_moves_for_piece(self, COORD_T start_row, COORD_T start_col)
    cpdef list compute_moves(self, State state)