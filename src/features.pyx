"""Compute tablut heuristics."""

from game_basics import State, Turn, Move, Cell, Masks, DTypes, Consts, Coords
from game_basics cimport State, Move, CELL_T, BOOL_T, COORD_T, HEUR_T

import numpy as np
cimport numpy as np
from collections import deque


cdef class FeatureEvaluator:
    """Abstract class defining the interface of a feature evaluator."""
    cpdef np.ndarray evaluate(self, State state):
        """Evaluate given state."""
        pass

cdef class BlackFeatureEvaluator(FeatureEvaluator):
    """Class that takes a State object and evaluates its features for use in black heuristics."""

    def __init__(self):
        self.column_names=[
            "white_pawns_captured",
            "black_pawns",
            "king_straight_escape_paths",
            "king_escape_paths",
            "threats_to_black",
            "rhombus_pattern",
            "black_surrounding_white"
        ]

    cdef compute_masks(self):
        """Compute the masks necessary for feature evaluation."""
        self.white_mask = (self.state.board == Cell.WHITE).astype(DTypes.BOOL) | (self.state.board == Cell.KING).astype(DTypes.BOOL)
        self.white_mask_view = self.white_mask
        self.black_mask = (self.state.board == Cell.BLACK).astype(DTypes.BOOL) 
        self.black_mask_view = self.black_mask
        self.obstacle_mask = self.black_mask | self.white_mask | Masks.campborders_throne
        self.obstacle_mask_view = self.obstacle_mask

    cdef compute_king_position(self):
        """Compute the position of the king and store it for later use."""
        cdef np.ndarray king_position = np.argwhere(self.state.board == Cell.KING)[0]
        self.king_row = king_position[0]
        self.king_col = king_position[1]
    
    cdef HEUR_T count_black_surrounding(self, COORD_T row, COORD_T col):
        """Count the black pieces surrounding the cell with gien coordinates."""
        cdef tuple directions = (
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        )
        cdef unsigned int n = len(directions)
        cdef tuple d
        cdef COORD_T dr, dc
        cdef HEUR_T count = 0

        for i in range(n):
            d = directions[i]
            dr, dc = d[0], d[1]
            if 0 <= row + dr <= 8 and 0 <= col + dc <= 8 and self.state.board_view[row + dr, col + dc] == Cell.BLACK:
                count += 1
        return count
    
    cdef HEUR_T count_black_surrounding_white(self):
        """Count the number of black pawns surrounding white pawns."""
        cdef tuple coord_array = np.where(self.white_mask)
        cdef tuple coord, coord_tuple
        cdef unsigned int n, i
        cdef COORD_T row, col
        cdef HEUR_T count = 0

        coord_tuple = tuple(zip(coord_array[0], coord_array[1]))
        n = len(coord_tuple)
        for i in range(n):
            coord = coord_tuple[i]
            row = coord[0]
            col = coord[1]
            count += self.count_black_surrounding(row, col)
        return count

    cdef HEUR_T count_king_escape_paths(self):
        """Counter the number of escape routes allowing the king to escape."""
        # Use a BFS to count the number of escape paths

        cdef COORD_T start_x = self.king_row
        cdef COORD_T start_y = self.king_col

        cdef HEUR_T escape_routes = 0
        cdef tuple directions = ((-1, 0), (1, 0), (0, -1), (0, 1))
        cdef tuple direction
        cdef unsigned int n = 4
        cdef unsigned int i

        cdef int rows = Consts.SIDE
        cdef int cols = Consts.SIDE
        cdef np.ndarray[BOOL_T, ndim=2] visited = np.zeros((rows, cols), dtype=DTypes.BOOL)

        queue = deque([(start_x, start_y)])
        visited[start_x, start_y] = 1

        while queue:
            x, y = queue.popleft()

            # Check if the current position is at the border of the submask
            if Masks.escapes_view[x,y]:
                escape_routes += 1
                continue

            # Explore neighbors
            for i in range(n):
                direction = directions[i]
                nx = x + direction[0]
                ny = y + direction[1]
                if 0 <= nx < rows and 0 <= ny < cols and not visited[nx, ny] and not self.obstacle_mask[nx, ny]:
                    queue.append((nx, ny))
                    visited[nx, ny] = 1

        return escape_routes
    
    cdef HEUR_T count_king_straight_escape_paths(self):
        """Count the number of straight unimpeded paths the king has to escape."""
        cdef COORD_T start_row = self.king_row
        cdef COORD_T start_col = self.king_col
        cdef COORD_T directions[4][2]
        directions[0] = (0, -1)  # Left
        directions[1] = (0, 1)   # Right
        directions[2] = (-1, 0)  # Up
        directions[3] = (1, 0)   # Down
        cdef unsigned int i, n
        cdef COORD_T dr, dc
        cdef COORD_T end_row, end_col
        cdef HEUR_T count = 0

        n = 4
        for i in range(n):
            dr = directions[i][0]
            dc = directions[i][1]
            end_row = start_row + dr
            end_col = start_col + dc
            
            while 0 <= end_row < Consts.SIDE and 0 <= end_col < Consts.SIDE:
                if self.obstacle_mask_view[end_row, end_col]:
                    break
                elif Masks.escapes_view[end_row, end_col]:
                    count += 1

                end_row += dr
                end_col += dc

        return count
    
    cdef HEUR_T count_threats_to_black_at(self, start_row, start_col):
        """Count the number of threats for pawn at given coordinates."""
        cdef COORD_T directions[4][2]
        directions[0] = (0, -1)  # Left
        directions[1] = (0, 1)   # Right
        directions[2] = (-1, 0)  # Up
        directions[3] = (1, 0)   # Down

        cdef HEUR_T threat_count = 0
        cdef COORD_T row, col, i, j, direction_idx, nx, ny, inv_row, inv_col

        for direction_idx in range(4):
            row = start_row + directions[direction_idx][0]
            col = start_col + directions[direction_idx][1]
            inv_row = start_row - directions[direction_idx][0]
            inv_col = start_col - directions[direction_idx][1] 

            if (0 <= row < Consts.SIDE and 0 <= col < Consts.SIDE) and (0 <= inv_row < Consts.SIDE and 0 <= inv_col < Consts.SIDE) and self.state.board_view[row, col] == Cell.EMPTY and (self.state.board_view[inv_row, inv_col] == Cell.WHITE or self.state.board_view[inv_row, inv_col] == Cell.KING or (Masks.campborders_throne_view[inv_row, inv_col] and not Masks.camps_view[start_row, start_col])):  # If the side is free
                for i in range(4):  # Check three other directions
                    if directions[i][0] == - directions[direction_idx][0] and directions[i][1] == - directions[direction_idx][1]:  # Do not check the starting cell
                        continue

                    nx = row + directions[i][0]
                    ny = col + directions[i][1]

                    while 0 <= nx < Consts.SIDE and 0 <= ny < Consts.SIDE:
                        if self.state.board_view[nx, ny] == Cell.KING or self.state.board_view[nx, ny] == Cell.WHITE:  # If there is a piece that can move to this position
                            threat_count += 1
                            break
                        nx += directions[i][0]
                        ny += directions[i][1]

        return threat_count

    cdef HEUR_T count_threats_to_black(self):
        """Count the number threats to black pawns."""
        cdef tuple coords_array
        cdef tuple coords_tpl
        cdef HEUR_T count = 0
        cdef unsigned int i
        cdef unsigned int n
        cdef COORD_T row, col
        cdef tuple coord

        coords_array = np.where(self.black_mask)
        coords_tpl = tuple(zip(coords_array[0], coords_array[1]))
        n = len(coords_tpl)
        for i in range(n):
            coord = coords_tpl[i]
            row = coord[0]
            col = coord[1]
            count += self.count_threats_to_black_at(row, col)
        return count

    cdef HEUR_T count_black_in_rhombus(self):
        """Count number of black pawns in rhombus pattern."""
        cdef HEUR_T count = np.count_nonzero(self.state.board[Masks.rhombus.astype(bool)] == Cell.BLACK)
        return count

    cdef HEUR_T count_white_pawns_captured(self):
        """Return number of white pawns captured."""
        cdef HEUR_T count = np.count_nonzero(self.white_mask)
        return 9 - count

    cdef HEUR_T count_black_pawns(self):
        """Return number of black pawns on the board."""
        cdef HEUR_T count = np.count_nonzero(self.black_mask)
        return count

    cpdef np.ndarray evaluate(self, State state):
        """Evaluate the given state."""
        self.state = state

        self.compute_masks()
        self.compute_king_position()

        return np.array([
            self.count_white_pawns_captured(),
            self.count_black_pawns(),
            self.count_king_straight_escape_paths(),
            self.count_king_escape_paths(),
            self.count_threats_to_black(),
            self.count_black_in_rhombus(),
            self.count_black_surrounding_white()
        ], dtype=DTypes.HEUR).reshape(1,-1)

cdef class WhiteFeatureEvaluator(FeatureEvaluator):
    """Class that takes a State object and evaluates its features for use in white heuristics."""

    def __init__(self):
        self.column_names = [
            "white_piece_threat_level",
            "king_escape_safety",
            "white_pawn_positioning",
            "king_capture_risk",
            "king_mobility"
        ]

    cdef compute_masks(self):
        """Compute the masks necessary for feature evaluation."""
        self.white_mask = (self.state.board == Cell.WHITE).astype(DTypes.BOOL)
        self.white_mask_view = self.white_mask
        self.black_mask = (self.state.board == Cell.BLACK).astype(DTypes.BOOL)
        self.black_mask_view = self.black_mask
        self.obstacle_mask = self.black_mask | self.white_mask | Masks.campborders_throne
        self.obstacle_mask_view = self.obstacle_mask

    cdef compute_king_position(self):
        """Compute the position of the king and store it for later use."""
        cdef np.ndarray king_position = np.argwhere(self.state.board == Cell.KING)[0]
        self.king_row = king_position[0]
        self.king_col = king_position[1]

    cdef HEUR_T count_black_surrounding(self, COORD_T row, COORD_T col):
        """Count the black pieces surrounding the cell with gien coordinates."""
        cdef tuple directions = (
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        )
        cdef unsigned int n = len(directions)
        cdef tuple d
        cdef COORD_T dr, dc
        cdef HEUR_T count = 0

        for i in range(n):
            d = directions[i]
            dr, dc = d[0], d[1]
            if 0 <= row + dr <= 8 and 0 <= col + dc <= 8 and self.state.board_view[row + dr, col + dc] == Cell.BLACK:
                count += 1
        return count

    cdef HEUR_T white_piece_threat_level(self):
        """Calculate the risk of white pieces being captured."""
        cdef tuple coord_array = np.where(self.white_mask)
        cdef tuple coord_tuple = tuple(zip(coord_array[0], coord_array[1]))
        cdef unsigned int n = len(coord_tuple)
        cdef COORD_T row, col
        cdef HEUR_T risk = 0

        for coord in coord_tuple:
            row, col = coord[0], coord[1]
            risk += self.count_black_surrounding(row, col)

        return risk

    cdef HEUR_T king_escape_safety(self):
        """Calculate the king's distance from corners and safety based on black pawns."""
        cdef np.ndarray corners = np.array([[0, 0], [0, 8], [8, 0], [8, 8]], dtype=DTypes.COORD)
        cdef np.ndarray distances = np.abs(corners - np.array([self.king_row, self.king_col])).sum(axis=1)
        cdef HEUR_T min_distance = distances.min()

        cdef HEUR_T black_pawns_near_king = self.count_black_surrounding(self.king_row, self.king_col)
        return min_distance - black_pawns_near_king * 2

    cdef HEUR_T white_pawn_positioning(self):
        """Calculate the strategic arrangement of white pawns relative to the king."""
        cdef tuple coord_array = np.where(self.white_mask)
        cdef tuple coord_tuple = tuple(zip(coord_array[0], coord_array[1]))
        cdef unsigned int n = len(coord_tuple)
        cdef HEUR_T distribution_score = 0
        cdef COORD_T row, col

        for coord in coord_tuple:
            row, col = coord[0], coord[1]
            distribution_score += np.abs(row - self.king_row) + np.abs(col - self.king_col)

        return distribution_score / n if n > 0 else 0

    cdef HEUR_T king_capture_risk(self):
        """Evaluate the defense of the king against potential black captures."""
        cdef HEUR_T threats = self.count_black_surrounding(self.king_row, self.king_col)
        return -100 if threats >= 2 else 0

    cdef HEUR_T king_mobility(self):
        """Evaluate the king's movement options for maintaining a balanced position."""
        cdef COORD_T start_row = self.king_row
        cdef COORD_T start_col = self.king_col
        cdef COORD_T directions[4][2]
        directions[0] = (0, -1)  # Left
        directions[1] = (0, 1)   # Right
        directions[2] = (-1, 0)  # Up
        directions[3] = (1, 0)   # Down
        cdef HEUR_T movement_score = 0
        cdef unsigned int i

        for i in range(4):
            dr, dc = directions[i][0], directions[i][1]
            row, col = start_row + dr, start_col + dc

            while 0 <= row < Consts.SIDE and 0 <= col < Consts.SIDE:
                if self.obstacle_mask[row, col]:
                    break
                movement_score += 1
                row += dr
                col += dc

        return movement_score

    cpdef np.ndarray evaluate(self, State state):
        """Evaluate the given state."""
        self.state = state

        self.compute_masks()
        self.compute_king_position()

        return np.array([
            self.white_piece_threat_level(),
            self.king_escape_safety(),
            self.white_pawn_positioning(),
            self.king_capture_risk(),
            self.king_mobility()
        ], dtype=DTypes.HEUR).reshape(1, -1)