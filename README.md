# Tablut

Mimir is our player for the Tablut challenge (Ashton rules), a group project for an AI course at the University of Bologna.

Team: [Saad Qasim Abbasi](https://github.com/SaadQAbbasi), [Francesco Riccardo Crescenzi](https://github.com/francescoriccardocrescenzi) and [Jacopo](https://github.com/jacopopper).

It's an alpha-beta minimax with iterative deepening and a hand-tuned linear evaluation, one set of features for each colour. The game logic and search are in Cython for speed.

## Setup

You need Python 3, a C compiler and the [Tablut server](https://github.com/AGalassi/TablutCompetition).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd src && python setup.py build_ext --inplace
```

## Run

Start the server, then launch one player per colour:

```bash
./runmyplayer.sh WHITE 60 localhost minimax 3
./runmyplayer.sh BLACK 60 localhost minimax 3
```

The arguments are colour, timeout in seconds, server IP, agent (`minimax`, `naive` or `random`) and max depth. The max depth is required but currently unused: minimax keeps searching deeper until the time runs out.
