"""Classes to handle basic aspects of the game."""

import numpy as np
cimport numpy as np

# Data types
ctypedef np.uint8_t CELL_T
ctypedef np.uint8_t BOOL_T
ctypedef Py_ssize_t COORD_T
ctypedef np.float32_t HEUR_T


cdef class State:
    """Class that represents game state."""

    cdef public np.ndarray board
    cdef public CELL_T[:, :] board_view
    cdef public unsigned int turn
    cdef public unsigned int ply


cdef class Move:
    """Class that represents moves."""

    cdef public COORD_T start_row
    cdef public COORD_T start_col
    cdef public COORD_T end_row
    cdef public COORD_T end_col
    cdef public State next_state

    cpdef dict to_dictionary(self)



