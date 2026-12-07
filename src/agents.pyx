"""Classes implementing Tablut agents."""

from legal_moves import LegalMoveGenerator
from legal_moves cimport LegalMoveGenerator
from game_basics import State, Turn, Move, Cell, Masks, DTypes, Consts
from game_basics cimport State, Move, CELL_T, BOOL_T, COORD_T, HEUR_T
from server import ServerInterface
from heuristics import Heuristic
from heuristics cimport Heuristic

import random
import time

cdef class Agent:
    """Abstract class that defines the behavior of a tablut agent."""

    cdef public str player_name
    cdef unsigned int color
    cdef str ip_address
    cdef float timeout
    cdef float timeout_buffer
    cdef LegalMoveGenerator move_generator
    cdef object server_interface
    cdef State current_state
    cdef object start_time

    def __init__(self, str player_name, unsigned int color, str ip_address="localhost", float timeout=60, float timeout_buffer=15, LegalMoveGenerator move_generator = LegalMoveGenerator()):
        self.player_name = player_name
        self.color = color
        self.ip_address = ip_address
        self.timeout = timeout
        self.timeout_buffer = timeout_buffer
        self.server_interface = ServerInterface(player_name=self.player_name, color=self.color, ip_address=self.ip_address)
        self.move_generator = move_generator

    cpdef connect(self):
        """Connect the agent to the server"""
        self.server_interface.connect()

    cpdef disconnect(self):
        """Disconnect the agent from the server"""
        self.server_interface.disconnect()

    cdef Move choose_move(self):
        """Chooses a move from all the legal moves available"""
        pass

    cpdef play(self, BOOL_T verbose = False):
        """Read the state, choose a move, send the move to the server"""
        # Since the server does not keep track of ply, we have to do it manually.
        cdef unsigned int ply = 0
        cdef Move chosen_move

        try: 
            while True:
                self.current_state = self.server_interface.read_current_state()
                self.current_state.ply = ply
                
                if self.current_state.turn == self.color: 
                    chosen_move = self.choose_move()
                    if verbose: 
                        print(f"CHOSEN MOVE at ply {ply}: {chosen_move}")
                    self.server_interface.send_move(chosen_move)  
                    
                elif self.current_state.turn in [Turn.WHITEWIN, Turn.BLACKWIN, Turn.DRAW]:
                    if verbose:
                        print(f"GAME OVER: {Turn.to_str[self.current_state.turn]}")   
                    return self.current_state.turn
                
                ply += 1  
        finally:
            self.disconnect()


cdef class RandomAgent(Agent):
    """Concrete tablut agent that plays randomly."""

    cdef Move choose_move(self):
        """Choose the move randomly"""
        cdef list legal_moves_with_features = list(self.move_generator.compute_moves(self.current_state))
        cdef list legal_moves = [mv for mv, _ in legal_moves_with_features]
        return random.choice(legal_moves)


cdef class NaiveAgent(Agent):
    """Concrete agent that evaluates all avaialable moves and choses the best one."""

    cdef Heuristic heuristic
    cdef unsigned int max_depth
    cdef unsigned int analyzed_moves

    def __init__(self, str player_name, unsigned int color, str ip_address, Heuristic heuristic, unsigned int max_depth, float timeout=60, float timeout_buffer=30):
        super().__init__(player_name, color, ip_address, timeout, timeout_buffer)
        self.heuristic = heuristic
        self.max_depth = max_depth

    cdef Move choose_move(self):
        cdef HEUR_T eval
        cdef HEUR_T best_eval = Consts.INF
        cdef Move best_move = None
        cdef list legal_moves_with_features

        self.analyzed_moves += 1

        legal_moves_with_features = list(self.move_generator.compute_moves(self.current_state))
        legal_moves_with_features.sort(key=lambda x: x[1], reverse=True)
        for mv, _ in legal_moves_with_features:
            eval = self.heuristic.evaluate(mv.next_state)
            if eval < best_eval:
                best_move = mv
                best_eval = eval
        
        print(f"Best value: {best_eval}")
        return best_move


cdef class MinimaxAgent(Agent):
    """Concrete tablut agent that plays according to a mini-max."""
    
    cdef Heuristic heuristic
    cdef unsigned int max_depth
    cdef unsigned int analyzed_moves

    def __init__(self, str player_name, unsigned int color, str ip_address, Heuristic heuristic, unsigned int max_depth, float timeout=60, float timeout_buffer=30):
        super().__init__(player_name, color, ip_address, timeout, timeout_buffer)
        self.heuristic = heuristic
        self.max_depth = max_depth

    cdef tuple minimax(self, State state, unsigned int depth, BOOL_T maximizing_player, HEUR_T alpha, HEUR_T beta):
        """Implementation of the minimax algorithm with alpha-beta pruning."""
        cdef HEUR_T eval, best_eval
        cdef Move best_move = None
        cdef list legal_moves_with_features
        cdef BOOL_T timeover = (time.time() - self.start_time > self.timeout - self.timeout_buffer)

        self.analyzed_moves += 1

        if depth == 0 or timeover:
            return self.heuristic.evaluate(state), None

        legal_moves_with_features = list(self.move_generator.compute_moves(state))
        legal_moves_with_features.sort(key=lambda x: x[1], reverse=True)

        if len(legal_moves_with_features) == 0:
            return self.heuristic.evaluate(state), None

        if maximizing_player:
            best_eval = -Consts.INF
            for move, _ in legal_moves_with_features:
                eval, _ = self.minimax(move.next_state, depth - 1, False, alpha, beta)
                if eval >= best_eval:
                    best_eval = eval
                    best_move = move
                if eval >= alpha:
                    alpha = eval
                if beta <= alpha:
                    break
            return best_eval, best_move
        else:
            best_eval = Consts.INF
            for move, _ in legal_moves_with_features:
                eval, _ = self.minimax(move.next_state, depth - 1, True, alpha, beta)
                if eval <= best_eval:
                    best_eval = eval
                    best_move = move
                if eval <= beta:
                    beta = eval
                if beta <= alpha:
                    break
            return best_eval, best_move

    cdef Move choose_move(self):
        """Choose the move using the minimax algorithm without alpha-beta pruning."""
        cdef Move move, best_move = None
        cdef HEUR_T best_value = -Consts.INF if (self.color == Turn.WHITE) else +Consts.INF
        cdef HEUR_T value
        cdef BOOL_T maximizing_player = (self.color == Turn.WHITE)
        cdef unsigned int depth = 1
        cdef float time_left

        self.start_time = time.time()
        self.analyzed_moves = 0

        time_left = (self.timeout - self.timeout_buffer) - (time.time() - self.start_time)
        print(f"Timer starts with initial time: {time_left}")

        while time_left > 0:
            print(f"Searching at depth: {depth}")
            value, move = self.minimax(self.current_state, depth, maximizing_player, -Consts.INF, Consts.INF)
            if maximizing_player:
                if value >= best_value and move is not None:
                    best_value = value
                    best_move = move
            else:
                if value <= best_value and move is not None:
                    best_value = value
                    best_move = move

            time_left = (self.timeout - self.timeout_buffer) - (time.time() - self.start_time)
            print(f"Time left: {time_left}")
            depth += 1

        print(f"Best value: {best_value}")
        print(f"Number of analyzed moves: {self.analyzed_moves}")

        return best_move

