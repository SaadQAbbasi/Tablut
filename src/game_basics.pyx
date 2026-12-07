"""Classes to handle basic aspects of the game."""

import numpy as np
cimport numpy as np


class DTypes:
    """Data types used in the project."""
    
    # Numpy datatypes
    CELL = np.uint8
    BOOL = np.uint8
    HEUR = np.float32
    COORD = np.int32


cdef class Constants:
    """Constants of the game."""
    
    # Board shape
    cdef public unsigned int NDIM
    cdef public COORD_T SIDE
    cdef public HEUR_T INF

    def __init__(self):
        self.NDIM = 2
        self.SIDE = 9
        self.INF = np.float32(np.inf)

# Allow users to access members without initializing object manually
Consts = Constants()


cdef class BooleanMasks:
    """Struct grouping Boolean masks together."""
    
    cdef public np.ndarray throne # selects the throne
    cdef public np.ndarray corners # selects the 4 corners
    cdef public np.ndarray camps # selects the camps
    cdef public np.ndarray campborders_throne # selects cells that can stop the motion of a pawn that is already outside a camp
    cdef public np.ndarray escapes # selects escape cells
    cdef public np.ndarray upper_left # selects the upper left area of influence
    cdef public np.ndarray center # selects the center area of influence
    cdef public np.ndarray big_x # big X patter
    cdef public np.ndarray rhombus # rhombus patter
    cdef public BOOL_T[:, :] throne_view
    cdef public BOOL_T[:, :] corners_view
    cdef public BOOL_T[:, :] camps_view
    cdef public BOOL_T[:, :] campborders_throne_view
    cdef public BOOL_T[:, :] escapes_view
    cdef public BOOL_T[:, :] upper_left_view
    cdef public BOOL_T[:, :] center_view
    cdef public BOOL_T[:, :] big_x_view
    cdef public BOOL_T[:, :] rhombus_view

    def __init__(self):
        self.throne = np.array([
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, True, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False, False]
        ], dtype=DTypes.BOOL)
        self.corners = np.array([
            [True, False, False, False, False, False, False, False, True],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [True, False, False, False, False, False, False, False, True]
        ], dtype=DTypes.BOOL)
        self.camps = np.array([
            [False, False, False, True, True, True, False, False, False],
            [False, False, False, False, True, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [True, False, False, False, False, False, False, False, True],
            [True, True, False, False, False, False, False, True, True],
            [True, False, False, False, False, False, False, False, True],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, True, False, False, False, False],
            [False, False, False, True, True, True, False, False, False]
        ], dtype=DTypes.BOOL)
        self.campborders_throne = np.array([
            [False, False, False, True, False, True, False, False, False],
            [False, False, False, False, True, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [True, False, False, False, False, False, False, False, True],
            [False, True, False, False, True, False, False, True, False],
            [True, False, False, False, False, False, False, False, True],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, True, False, False, False, False],
            [False, False, False, True, False, True, False, False, False]
        ], dtype=DTypes.BOOL)
        self.escapes = np.array([
            [False, True, True, False, False, False, True, True, False],
            [True, False, False, False, False, False, False, False, True],
            [True, False, False, False, False, False, False, False, True],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [True, False, False, False, False, False, False, False, True],
            [True, False, False, False, False, False, False, False, True],
            [False, True, True, False, False, False, True, True, False]
        ], dtype=DTypes.BOOL)
        self.upper_left = np.array([
            [True, True, True, True, True, True, False, False, False],
            [True, True, True, True, True, False, False, False, False],
            [True, True, True, True, True, True, True, True, True],
            [True, True, True, True, True, True, True, True, True],
            [True, True, True, True, False, False, False, False, False],
            [True, False, True, True, False, False, False, False, False],
            [False, False, True, True, False, False, False, False, False],
            [False, False, True, True, False, False, False, False, False],
            [False, False, True, True, False, False, False, False, False]
        ], dtype=DTypes.BOOL)
        self.center = np.array([
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False, False],
            [False, False,  True,  True,  True,  True,  True, False, False],
            [False, False,  True,  True,  True,  True,  True, False, False],
            [False, False,  True,  True,  True,  True,  True, False, False],
            [False, False,  True,  True,  True,  True,  True, False, False],
            [False, False,  True,  True,  True,  True,  True, False, False],
            [False, False, False, False, False, False, False, False, False],
            [False, False, False, False, False, False, False, False, False]
        ], dtype=DTypes.BOOL)
        self.big_x = np.array([
            [False,  True,  True, False, False, False,  True,  True, False],
            [ True,  True,  True, False, False, False,  True,  True,  True],
            [ True,  True,  True,  True, False,  True,  True,  True,  True],
            [False, False,  True,  True,  True,  True,  True, False, False],
            [False, False, False,  True,  True,  True, False, False, False],
            [False, False,  True,  True,  True,  True,  True, False, False],
            [ True,  True,  True,  True, False,  True,  True,  True,  True],
            [ True,  True,  True, False, False, False,  True,  True,  True],
            [False,  True,  True, False, False, False,  True,  True, False]
        ], dtype=DTypes.BOOL)
        self.rhombus = np.array([
            [False, False, False, False, False,  False, False, False, False],
            [False, False, True, False,  False,  False,  True, False, False],
            [False, True, False,  False,  False,  False,  False,  True, False],
            [False, False,  False,  False,  False,  False,  False,  False,  False],
            [False,  False,  False,  False,  False,  False,  False,  False,  False ],
            [False, False,  False,  False,  False,  False,  False,  False,  False],
            [False, True, False,  False,  False,  False,  False,  True, False],
            [False, False, True, False,  False,  False,  True, False, False],
            [False, False, False, False, False,  False, False, False, False]
        ], dtype=DTypes.BOOL)
        # self.rhombus = np.array([
        #     [False, False, False, False, False,  False, False, False, False],
        #     [False, False, False, True,  True,  True,  False, False, False],
        #     [False, False, True,  True,  True,  True,  True,  False, False],
        #     [False, True,  True,  True,  True,  True,  True,  True,  False],
        #     [False,  True,  True,  True,  False,  True,  True,  True,  False ],
        #     [False, True,  True,  True,  True,  True,  True,  True,  False],
        #     [False, False, True,  True,  True,  True,  True,  False, False],
        #     [False, False, False, True,  True,  True,  False, False, False],
        #     [False, False, False, False, False,  False, False, False, False]
        # ], dtype=DTypes.BOOL)

        self.throne_view = self.throne
        self.corners_view = self.corners
        self.camps_view = self.camps
        self.campborders_throne_view = self.campborders_throne
        self.escapes_view = self.escapes
        self.upper_left_view = self.upper_left
        self.center_view = self.center
        self.big_x_view = self.big_x
        self.rhombus_view = self.rhombus

# Allow users to access members without initializing object manually
Masks = BooleanMasks()


cdef class TurnEnum:
    """Enum representing turn and gameover state."""

    cdef public unsigned int WHITE
    cdef public unsigned int BLACK
    cdef public unsigned int WHITEWIN
    cdef public unsigned int BLACKWIN
    cdef public unsigned int DRAW

    cdef public dict to_int
    cdef public dict to_str

    def __init__(self):
        self.WHITE = 0
        self.BLACK = 1
        self.WHITEWIN = 2
        self.BLACKWIN = 3
        self.DRAW = 4

        self.to_int = {
            "WHITE": self.WHITE,
            "BLACK": self.BLACK,
            "WHITEWIN": self.WHITEWIN,
            "BLACKWIN": self.BLACKWIN,
            "DRAW": self.DRAW
        }
        self.to_str = {v: k for k,v in self.to_int.items()}

# Allow users to access members without initializing object manually
Turn = TurnEnum()


cdef class CellEnum:
    """Enum representing turn and gameover state."""

    cdef public CELL_T EMPTY
    cdef public CELL_T WHITE
    cdef public CELL_T BLACK
    cdef public CELL_T KING
    cdef public CELL_T THRONE

    cdef public dict to_int
    cdef public dict to_str

    def __init__(self):
        self.EMPTY = <CELL_T>0
        self.WHITE = <CELL_T>1
        self.BLACK = <CELL_T>2
        self.KING = <CELL_T>3
        self.THRONE = <CELL_T>4

        self.to_int = {
            "EMPTY": self.EMPTY,
            "WHITE": self.WHITE,
            "BLACK": self.BLACK,
            "KING": self.KING,
            "THRONE": self.THRONE
        }
        self.to_str = {v: k for k,v in self.to_int.items()}

# Allow users to access members without initializing object manually
Cell = CellEnum()


cdef class Coordinates:
    """Class converting between the int representation of coordinates and the string representation."""

    cpdef str to_str(self, COORD_T row, COORD_T col):
        """Convert int coodinates to string."""
        cdef str letter = chr(col + 65)
        cdef str digit = str(row + 1)
        return "{}{}".format(letter, digit)

# Allow users to access members without initializing object manually
Coords = Coordinates()

cdef class State:
    """Class that represents game state."""

    def __init__(self, np.ndarray board, unsigned int turn, unsigned int ply):
        self.board = board
        self.board_view = board
        self.turn = turn
        self.ply = ply
    
    @classmethod
    def from_dictionary(cls, dict dictionary):
        """Initialize from dictionary."""
        cdef CELL_T[:, :] board_view
        cdef COORD_T i, j
        cdef str cell_str
        cdef CELL_T cell
        cdef str turn_str
        cdef unsigned int turn
        cdef unsigned int ply = 0

        # Cast board
        board = np.zeros((Consts.SIDE,Consts.SIDE), dtype=DTypes.CELL)
        board_view = board
        for i in range(Consts.SIDE):
            for j in range(Consts.SIDE):
                cell_str = dictionary["board"][i][j]
                cell = Cell.to_int[cell_str]
                board_view[i,j] = <CELL_T>cell

        # Cast turn
        turn_str = dictionary["turn"]
        turn = Turn.to_int[turn_str]

        return cls(board, turn, ply)


cdef class Move:
    """Class that represents moves."""

    def __init__(
        self, COORD_T start_row, COORD_T start_col, COORD_T end_row, COORD_T end_col, State next_state):
        self.start_row = start_row
        self.start_col = start_col
        self.end_row = end_row
        self.end_col = end_col
        self.next_state = next_state

    cpdef dict to_dictionary(self):
        """Convert instance of Move to dictionary."""

        cdef dict dictionary
        cdef str start_cell
        cdef str end_cell

        start_cell = Coords.to_str(self.start_row, self.start_col)
        end_cell = Coords.to_str(self.end_row, self.end_col)

        dictionary = {
            "from": start_cell,
            "to": end_cell
        }

        return dictionary
    
    def __str__(self):
        """Convert to string."""
        cdef str start_cell
        cdef str end_cell

        start_cell = Coords.to_str(self.start_row, self.start_col)
        end_cell = Coords.to_str(self.end_row, self.end_col)
        return "{} -> {}".format(start_cell, end_cell)



