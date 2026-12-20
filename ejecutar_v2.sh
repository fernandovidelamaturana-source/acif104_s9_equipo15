#!/usr/bin/env bash

set -e

cd "$(dirname "$0")"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONFAULTHANDLER=1

case "${1:-app}" in

    app)
        python -m streamlit run \
            Entregable/frontend/app.py \
            --server.port 8502 \
            --server.address 127.0.0.1 \
            --server.fileWatcherType none \
            --browser.gatherUsageStats false
        ;;

    test)
        python Entregable/10_pruebas_integracion.py
        ;;

    ml)
        python Entregable/08_refinamiento_ml.py
        ;;

    dl)
        python Entregable/09_refinamiento_dl.py
        ;;

    evaluar)
        echo "Evaluacion retrospectiva TEST 2025"
        python Entregable/11_evaluacion_complementaria.py
        ;;

    shap)
        python Entregable/12_explicabilidad_dl.py
        ;;

    errores)
        python Entregable/13_analisis_errores.py
        ;;

    monitoreo)
        python Entregable/14_monitoreo_avanzado.py
        ;;

    frontend)
        python Entregable/15_pruebas_frontend.py
        ;;


    calibracion)
        python Entregable/16_evaluacion_calibracion.py
        ;;

    incertidumbre)
        python Entregable/17_incertidumbre_estadistica.py
        ;;

    trazabilidad)
        python Entregable/18_trazabilidad_dataset.py
        ;;

    verificar)
        python Entregable/10_pruebas_integracion.py
        python Entregable/14_monitoreo_avanzado.py
        python Entregable/15_pruebas_frontend.py
        ;;

    *)
        echo "Comandos disponibles:"
        echo "app test ml dl evaluar shap errores"
        echo "monitoreo frontend verificar"
        echo "calibracion incertidumbre trazabilidad"
        exit 1
        ;;

esac
