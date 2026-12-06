#!/usr/bin/env bash

set -e

cd "$(dirname "$0")"

# Configuracion estable verificada en macOS ARM64
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONFAULTHANDLER=1

case "${1:-app}" in

    app)
        echo "Iniciando Cuidemonos IA v2.0"
        python -m streamlit run Entregable/frontend/app.py \
            --server.port 8502 \
            --server.address 127.0.0.1 \
            --browser.gatherUsageStats false
        ;;

    test)
        echo "Ejecutando pruebas de integracion"
        python Entregable/10_pruebas_integracion.py
        ;;

    ml)
        echo "Refinamiento Machine Learning"
        python Entregable/08_refinamiento_ml.py
        ;;

    dl)
        echo "Refinamiento Deep Learning"
        python Entregable/09_refinamiento_dl.py
        ;;

    *)
        echo "Uso: bash ejecutar_v2.sh [app|test|ml|dl]"
        exit 1
        ;;

esac
