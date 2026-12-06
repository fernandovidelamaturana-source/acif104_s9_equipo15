#!/usr/bin/env bash

set -e

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"

echo "Verificando version de Python"

"$PYTHON" -c '
import sys
assert sys.version_info[:2] == (3, 12), \
    "Se requiere Python 3.12"
print(sys.version)
'

echo "Creando entorno virtual"

"$PYTHON" -m venv .venv

echo "Instalando dependencias"

.venv/bin/python -m pip install \
    -r requirements.txt

.venv/bin/python -m pip check

echo "Instalacion completada"
echo "Activar: source .venv/bin/activate"
echo "Ejecutar: bash ejecutar_v2.sh app"
