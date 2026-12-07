"""Module that communicates with the tablut server."""

import socket
import struct
import json
import time

from game_basics import Turn, State, Move
from utils import receive_all

class ServerInterface:
    """Convenient Python interface for the tablut server.
    
    Instructions for use:
        -> turn on the server
        -> instantiate a ServerInterface object specifying the color of the player, the name of the player,
            and the IP address of the server
        -> enstablish a connection to the server
        -> read current state from the server
        -> send a move to the server
        -> read current state (the result of your move)
        -> read current state (the results of your opponent's move)
        -> send another move
        ...
        and so on until the game ends.
        -> close connection to free up resources.

        WARNING: When the game ends, the server will send one last state to each player.
        The turn attribute of this state will be of value Turn.BLACKWIN, Turn.WHITEWIN, or
        Turn.DRAW. If you try to read the state again you will get a broken 
        connection error.
    """

    color_to_port = {
        Turn.WHITE: 5800,
        Turn.BLACK: 5801
    }

    # Time (in seconds) between attempts to connect to the server 
    # if the server is not accepting the connection.
    cooldown_period = 1
    
    def __init__(self, player_name, color, ip_address = "localhost"):
        """Set up the interface and compute the socket address."""
        self.player_name = player_name
        self.color = color
        self.ip_address = ip_address
        self.port = self.color_to_port[color]
        self.socket_address = (ip_address, self.port)

        self.socket = None

    def connect(self):
        """Connect to the server.
        
        If attempting connection results in a ConnectionRefusedError, the method will
        try again after a cooldown period. If an error takes place while communicating
        the name of the player to the server, the error will be handled and passed
        to the interpreter.
        """
        # Create socket and enstablish connection
        connected = False
        while not connected:
            try:
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.socket.connect(self.socket_address)
                connected = True
            except ConnectionRefusedError:
                print("Attempting to connect to the server...")
                time.sleep(self.cooldown_period)
        
        # Send player name
        try:
            self.socket.send(struct.pack('>i', len(self.player_name)))
            self.socket.send(self.player_name.encode())
        except ConnectionError as e:
            print("An error occurred while sending the player name.")
            self.disconnect()
            raise e  
    
    def read_current_state(self) -> State:
        """Get representation of the current state."""
        try:
            # Receive the length of the state byte representation
            length_bytes = receive_all(self.socket, 4)
            length = struct.unpack('>i',length_bytes)[0]

            # Receive the state
            current_state_bytes = receive_all(self.socket, length)
            current_state_dict = json.loads(current_state_bytes)
            try:
                current_state = State.from_dictionary(current_state_dict)
            except Exception as e:
                print("FINAL STATE ERRORRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRR")
                print(current_state_dict)
                raise e
            return current_state
        except ConnectionError as e:
            print("An error occurred while reading state.")
            self.disconnect()
            raise e

    def send_move(self, move: Move):
        """Send move to the server and return the current state."""
        try:
            move_json = json.dumps(move.to_dictionary()) 
            self.socket.send(struct.pack('>i', len(move_json)))
            self.socket.send(move_json.encode())
        except ConnectionError as e:
            print("An error occurred while sending a move.")
            self.disconnect()
            raise e

    def disconnect(self):
        """Close connection with the server."""
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        print("Socket closed.")
    