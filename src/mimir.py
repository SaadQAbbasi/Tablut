from game_basics import Turn
from agents import RandomAgent, MinimaxAgent, NaiveAgent
from heuristics import FeatureHeuristic
from features import BlackFeatureEvaluator, WhiteFeatureEvaluator

import os
import pickle
import argparse
import warnings
import numpy as np

if __name__ == "__main__":
    # sklearn and pytorch produce irrelevant warnings
    warnings.filterwarnings("ignore")
    
    # Define and parse arguments
    parser = argparse.ArgumentParser(description="Create a Mimir tablut agent and play a match on the server.")
    parser.add_argument("color", type=str, help="The color of the player (either WHITE or BLACK).")
    parser.add_argument("timeout", type=int, help="The maximum computation time per turn (integer representing seconds).")
    parser.add_argument("ip", type=str, help="The ip address of the server.")
    parser.add_argument("--agent", type=str, required=False, default="alphabeta", help="The type of agent used.")
    parser.add_argument("--name", type=str, required=False, default="Mimir", help="Name of the agent.")
    parser.add_argument("--max-depth", type=int, required=False, default=2, help="Max depth.")
    parser.add_argument("--timeout-buffer", type=int, required=False, default=15, help="Timeout buffer.")
    parser.add_argument("--model", type=str, required=False, default="", help="Path to the .pth file storing the model.")
    args = parser.parse_args()

    # Validate color
    if args.color.upper() not in ["WHITE", "BLACK"]:
        raise ValueError("The first argument must be a valid color, either BLACK or WHITE.")
    # WARNING: As of yet, we are not validating the IP address.
    # We might implement this check in the future.
    
    # Create parameters of the agent
    color = Turn.to_int[args.color.upper()]
    agent_type = args.agent.lower()

    # Select the appropriate evaluator and weights based on the player's color
    if args.color.upper() == "WHITE":
        evaluator = WhiteFeatureEvaluator()
        weights = np.array([
            -50,    # Vulnerability to capture
            +300,   # King distance and safety
            +100,   # External pawn distribution
            -700,   # King defense
            +500    # King movement
        ])
    else:  # BLACK player
        evaluator = BlackFeatureEvaluator()
        weights = np.array([
            -200, 0, +1000, +100, +100, 0, -50
        ])

    # Create and start the agent
    if agent_type == "random":
        agent = RandomAgent(args.name, color, args.ip, args.timeout, args.timeout_buffer)
    elif agent_type == "naive":
        heuristic = FeatureHeuristic(evaluator, weights)
        agent = NaiveAgent(args.name, color, args.ip, heuristic, max_depth=args.max_depth, timeout=args.timeout, timeout_buffer=args.timeout_buffer)
    elif agent_type == "minimax":
        heuristic = FeatureHeuristic(evaluator, weights)
        agent = MinimaxAgent(args.name, color, args.ip, heuristic, max_depth=args.max_depth, timeout=args.timeout, timeout_buffer=args.timeout_buffer)
    else:
        raise ValueError("Invalid agent type. The agent must be either 'random', 'naive', or 'minimax'.")

    # Connect and start the agent
    agent.connect()
    print(f"{args.name} connected.")
    agent.play(verbose=True)
