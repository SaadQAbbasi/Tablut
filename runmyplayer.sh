#!/bin/bash

# Controlla se sono stati passati abbastanza argomenti
if [ "$#" -lt 5 ]; then
    echo "Usage: $0 <color> <timeout> <ip_address> <agent> <max_depth>"
    echo "Example: $0 BLACK 30 localhost minimax 3"
    exit 1
fi

# Leggi gli argomenti
COLOR=$1
TIMEOUT=$2
IP_ADDRESS=$3
AGENT=$4
MAX_DEPTH=$5

# Nome dell'agente (opzionale, usa "Mimir" come predefinito)
NAME=${6:-Mimir}

# Directory corrente
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Passa ai file sorgente
cd "$SCRIPT_DIR/src"

# Esegui mimir.py
python mimir.py "$COLOR" "$TIMEOUT" "$IP_ADDRESS" --agent "$AGENT" --name "$NAME" --max-depth "$MAX_DEPTH"