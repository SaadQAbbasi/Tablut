"""Miscellaneous functions used to implement and test the random player."""

import subprocess

def new_shell(command, perm_shell):
    """Create new command that executes the command in input in a new cell."""
    command = f"{command}; exec bash"
    return ["gnome-terminal", "--", "bash", "-c", command]

def execute_command(command, cwd, perm_shell=False):
    """Execute given command in an external shell."""
    return subprocess.Popen(new_shell(command, perm_shell), cwd=cwd)

def receive_all(sock, length):
    """Helper function to receive the specified number of bytes."""
    data = bytearray()
    while len(data) < length:
        packet = sock.recv(length - len(data))
        if not packet:
            raise ConnectionError("Socket connection broken or closed")
        data.extend(packet)
    return data
