"""Compute and simulate legal moves given a state."""

from game_basics import State, Turn, Move, Cell, Masks, DTypes, Consts
from game_basics cimport State, Move, CELL_T, BOOL_T, COORD_T

import numpy as np
cimport numpy as np

cdef class LegalMoveGenerator:
    """Given a State object, compute all legal moves."""

    cdef compute_masks(self):
        """Compute masks useful during legal move computation."""
        self.white_mask = (self.state.board == Cell.WHITE).astype(DTypes.BOOL)
        #self.white_mask_view = self.white_mask
        self.black_mask = (self.state.board == Cell.BLACK).astype(DTypes.BOOL)
        #self.black_mask_view = self.black_mask
        self.nonempty_mask = (self.state.board != Cell.EMPTY).astype(DTypes.BOOL)
        #self.nonempty_mask_view = self.nonempty_mask
        self.king_mask = (self.state.board == Cell.KING).astype(DTypes.BOOL)
        #self.king_mask_view = self.king_mask

    cdef list compute_pieces(self):
        """Return a list of coordinates of pieces that have the color specified in self.state."""
        cdef np.ndarray mask
        cdef tuple coords

        if self.state.turn == Turn.WHITE:
            mask = self.white_mask | self.king_mask
        else:
            mask = self.black_mask
        coords = np.where(mask)
        return list(zip(coords[0], coords[1]))

    cdef tuple compute_next_state(self, COORD_T start_row, COORD_T start_col, COORD_T end_row, COORD_T end_col):
        """Return the state that follows from executing the given move on the current state.
        
        Together with the state, a tuple of features is returned so that an agent can
        use it for move ordering.
        """
        cdef np.ndarray new_board = self.state.board.copy()
        cdef CELL_T[:, :] new_board_view = new_board
        cdef CELL_T final_value, adj_value, beyond_value
        cdef COORD_T adj_row, adj_col, beyond_row, beyond_col
        cdef unsigned int new_turn = Turn.BLACK if self.state.turn == Turn.WHITE else Turn.WHITE
        cdef unsigned int new_ply = self.state.ply + 1
        
        # Variables for verifying if king is surrounded
        cdef unsigned int king_surrounded_count
        cdef COORD_T next_to_king_row
        cdef COORD_T next_to_king_col

        # Features
        cdef BOOL_T gameover = False
        cdef BOOL_T captured_enemy_piece = False
        cdef BOOL_T moved_near_king = False
        cdef BOOL_T king_moved = False

        # Define directions for capture checks
        cdef tuple directions = (
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1)
        )
        # Variables for iterating through directions
        cdef tuple d, d_
        cdef COORD_T n = len(directions)
        cdef COORD_T i, j

        # Move the piece
        new_board_view[end_row, end_col] = new_board[start_row, start_col]
        if start_row == 4 and start_col == 4:
            new_board[start_row, start_col] = Cell.THRONE
        else:
            new_board[start_row, start_col] = Cell.EMPTY

        # Check if the king has escaped
        if (new_board[Masks.escapes.astype(bool)] == Cell.KING).any():
            gameover = True
            new_turn = Turn.WHITEWIN
            return (State(new_board, new_turn, new_ply), (gameover, captured_enemy_piece, moved_near_king, king_moved))

        # Check if king has moved
        king_moved = (new_board_view[end_row, end_col] == Cell.KING)

        # Check capture.
        for i in range(n):
            d = directions[i]
            adj_row = end_row + d[0]
            adj_col = end_col + d[1]
            beyond_row = end_row + 2 * d[0]
            beyond_col = end_col + 2 * d[1]
            
            # Check for out of bound indices.
            if 0 <= adj_row <= 8 and 0 <= adj_col <= 8 and 0 <= beyond_row <= 8 and 0 <= beyond_col <= 8:
                final_value = new_board_view[end_row, end_col]
                adj_value = new_board_view[adj_row, adj_col]
                beyond_value = new_board_view[beyond_row, beyond_col]

                # Check if king is nearby
                if adj_value == Cell.KING:
                    moved_near_king = True

                # Check for white piece capturing black piece
                if final_value == Cell.WHITE or final_value == Cell.KING:
                    if adj_value == Cell.BLACK and (beyond_value == Cell.WHITE or beyond_value == Cell.BLACK or Masks.campborders_throne_view[beyond_row, beyond_col]) and not Masks.camps_view[adj_row, adj_col]:
                        new_board_view[adj_row, adj_col] = 0
                        captured_enemy_piece = True

                # Check for black piece capturing white piece
                elif final_value == Cell.BLACK:
                    
                    if adj_value == Cell.KING and adj_row == 4 and adj_col == 4:
                        king_surrounded_count = 0
                        for j in range(n):
                            d_ = directions[j]
                            next_to_king_row = 4 + d_[0]
                            next_to_king_col = 4 + d_[1]
                            if new_board_view[next_to_king_row, next_to_king_col] == Cell.BLACK:
                                king_surrounded_count += 1
                        if king_surrounded_count == 4:
                            new_board[4, 4] = Cell.THRONE
                            new_turn = Turn.BLACKWIN
                            captured_enemy_piece = True
                            gameover = True
                            return (State(new_board, new_turn, new_ply), (gameover, captured_enemy_piece, moved_near_king, king_moved))

                    elif adj_value == Cell.KING and ((adj_row == 4 and adj_col == 3) or (adj_row == 3 and adj_col == 4) or (adj_row == 4 and adj_col == 5) or (adj_row == 5 and adj_col == 4)) and (beyond_value == Cell.BLACK or Masks.camps_view[beyond_row, beyond_col]):
                        king_surrounded_count = 0
                        for j in range(n):
                            d_ = directions[j]
                            next_to_king_row = adj_row + d_[0]
                            next_to_king_col = adj_col + d_[1]
                            if new_board_view[next_to_king_row, next_to_king_col] == Cell.BLACK:
                                king_surrounded_count += 1
                        if king_surrounded_count == 3:
                            new_board[adj_row, adj_col] = Cell.EMPTY
                            new_turn = Turn.BLACKWIN
                            captured_enemy_piece = True
                            gameover = True
                            return (State(new_board, new_turn, new_ply), (gameover, captured_enemy_piece, moved_near_king, king_moved))

                    elif adj_value == Cell.KING and (beyond_value == Cell.BLACK or Masks.camps_view[beyond_row, beyond_col]):
                            new_board[adj_row, adj_col] = Cell.EMPTY
                            new_turn = Turn.BLACKWIN
                            captured_enemy_piece = True
                            gameover = True
                            return (State(new_board, new_turn, new_ply), (gameover, captured_enemy_piece, moved_near_king, king_moved))

                    elif adj_value == Cell.WHITE and (beyond_value == Cell.BLACK or Masks.campborders_throne_view[beyond_row, beyond_col]):
                        new_board_view[adj_row, adj_col] = 0
                        captured_enemy_piece = True

        return (State(new_board, new_turn, new_ply), (gameover, captured_enemy_piece, moved_near_king, king_moved))


    cdef list compute_moves_for_piece(self, COORD_T start_row, COORD_T start_col):
        """Return the legal moves the piece with given coordinates can make.
        
        The moves are returned as a list of tuples. Each tuple comes in the form
        (move, features), where move is a Move object and features is a tuple of
        features that an agent can use to order the moves.
        """
        cdef tuple directions = ((-1, 0), (1, 0), (0, -1), (0, 1))
        cdef unsigned int i, n
        cdef list moves = []
        cdef COORD_T dr, dc
        cdef COORD_T end_row, end_col
        cdef BOOL_T starting_in_camp = Masks.camps_view[start_row, start_col]
        cdef BOOL_T camp_exited

        cdef tuple next_state_computation
        cdef State next_state
        cdef tuple features
        cdef Move move


        n = len(directions)
        for i in range(n):
            camp_exited = False

            d = directions[i]
            dr = d[0]
            dc = d[1]
            end_row = start_row + dr
            end_col = start_col + dc
            
            while 0 <= end_row < Consts.SIDE and 0 <= end_col < Consts.SIDE:
                # Stop if you meet another pawn or the throne
                if self.state.board_view[end_row, end_col] != Cell.EMPTY:
                    break
                # Keep track of a black pawn exiting a camp
                if self.state.turn == Turn.BLACK and starting_in_camp and (not Masks.camps_view[end_row, end_col]):
                    camp_exited = True
                # Stop if you are entering a camp for the first time
                if (not starting_in_camp) and Masks.camps_view[end_row, end_col]:
                    break
                # Stop if you are re-entering a camp
                if self.state.turn == Turn.BLACK and camp_exited and Masks.camps_view[end_row, end_col]:
                    break
                
                next_state_computation = self.compute_next_state(start_row, start_col, end_row, end_col)
                next_state = next_state_computation[0]
                features = next_state_computation[1]
                move = Move(start_row, start_col, end_row, end_col, next_state)
                moves.append((move, features))
                
                end_row += dr
                end_col += dc

        return moves

    cpdef list compute_moves(self, State state):
        """Given a State object, return all legal moves.
        
        The moves are returned as a list of tuples. Each tuple comes in the form
        (move, features), where move is a Move object and features is a tuple of
        features that an agent can use to order the moves.
        
        The features are:
        -> gameover
        -> captured_enemy_piece
        -> moved_near_king
        -> king_moved
        """ 
        cdef list moves_and_features
        cdef list pieces
        cdef tuple start 
        cdef tuple move_feature
        cdef COORD_T start_row
        cdef COORD_T start_col
        
        if state.turn == Turn.WHITE or state.turn == Turn.BLACK:
            self.state = state 
            self.compute_masks()
            pieces = self.compute_pieces()

            moves_and_features = []
            for start in pieces:
                start_row = start[0]
                start_col = start[1]
                moves_and_features.extend(self.compute_moves_for_piece(start_row, start_col))
            return moves_and_features
        else:
            return []
