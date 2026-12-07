# Mimir — a Tablut AI player

Mimir is an AI agent for **Tablut** (Ashton rules), the Viking board game, written for the Tablut student challenge. It connects to the [TablutCompetition server](https://github.com/AGalassi/TablutCompetition) and plays a full match as either WHITE (king + defenders) or BLACK (attackers).

The performance-critical parts (board representation, legal move generation, feature evaluation and search) are written in **Cython** and compiled to native extensions.

## How it works

- **Search:** minimax with alpha-beta pruning and **iterative deepening**. The agent searches depth 1, 2, 3, … until the per-move time budget (`timeout - timeout_buffer`) runs out, then plays the best move found.
- **Move ordering:** legal moves are generated together with cheap features (captures, moving near the king, king moves) and sorted so that promising moves are searched first, which improves pruning.
- **Evaluation:** a linear heuristic (`FeatureHeuristic`): a weighted sum of hand-crafted, colour-specific features.
  - **WHITE:** vulnerability to capture, king distance to corners and safety, external pawn distribution, king defence, king mobility.
  - **BLACK:** white pawns captured, black pawns remaining, king straight escape paths, king escape paths, threats to black pawns, rhombus pattern, black pawns surrounding white pawns.

  Weights are set in `src/mimir.py`.

### Agents

| Agent     | Description |
|-----------|-------------|
| `minimax` | Alpha-beta minimax with iterative deepening (the competitive agent). |
| `naive`   | Greedy: evaluates every legal move one ply ahead and picks the best. |
| `random`  | Plays a random legal move. Handy for testing. |

## Project structure

```
.
├── runmyplayer.sh        # Launcher script
├── requirements.txt
└── src/
    ├── mimir.py          # Entry point: parses arguments, builds the agent, plays the match
    ├── server.py         # TCP/JSON client for the Tablut server
    ├── utils.py          # Socket helpers
    ├── setup.py          # Cython build script
    ├── game_basics.pyx   # Board, State, Move, Turn, constants and masks
    ├── legal_moves.pyx   # Legal move generation and capture rules
    ├── features.pyx      # WHITE / BLACK feature evaluators
    ├── heuristics.pyx    # Heuristic (weighted sum of features)
    └── agents.pyx        # Random, Naive and Minimax agents
```

## Requirements

- Python 3.10+ (tested with 3.14)
- A C compiler (`gcc` / `build-essential` on Linux, Xcode Command Line Tools on macOS)
- Python packages: `numpy`, `cython`, `setuptools`
- The Tablut server (Java), to play a match

## Setup

```bash
git clone git@github.com:SaadQAbbasi/Tablut-game-challenge-deploy.git
cd Tablut-game-challenge-deploy

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install the dependencies
pip install -r requirements.txt

# Compile the Cython modules (produces .so files in src/)
cd src
python setup.py build_ext --inplace
cd ..
```

Recompile with the same command whenever you change a `.pyx` / `.pxd` file.

## Running a match

### 1. Start the server

Clone and start the [TablutCompetition server](https://github.com/AGalassi/TablutCompetition) (follow its README). By default it listens on port **5800** for WHITE and **5801** for BLACK.

### 2. Start the players

With the virtual environment active, run:

```bash
./runmyplayer.sh <COLOR> <TIMEOUT> <SERVER_IP> <AGENT> <MAX_DEPTH> [NAME]
```

| Argument    | Description |
|-------------|-------------|
| `COLOR`     | `WHITE` or `BLACK` |
| `TIMEOUT`   | Time per move allowed by the server, in seconds (e.g. `60`) |
| `SERVER_IP` | Address of the server, e.g. `localhost` |
| `AGENT`     | `minimax`, `naive` or `random` |
| `MAX_DEPTH` | Required by the script, but the current agents ignore it: `minimax` keeps deepening until time runs out |
| `NAME`      | Optional player name, default `Mimir` |

For example, Mimir against itself on a local server, in two terminals:

```bash
./runmyplayer.sh WHITE 60 localhost minimax 3
./runmyplayer.sh BLACK 60 localhost minimax 3
```

You can also call the entry point directly from `src/`:

```bash
cd src
python mimir.py WHITE 60 localhost --agent minimax --name Mimir --max-depth 3 --timeout-buffer 15
```

`--timeout-buffer` (default 15 s) is the margin kept free of each move's time budget, so that the move reaches the server before the deadline. Lower it to search deeper and raise it on slow machines or networks. Always pass `--agent` explicitly: its default value (`alphabeta`) isn't a valid agent name.
