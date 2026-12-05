#!/usr/bin/env bash

set -e

cd "$(dirname "$0")/Entregable"

echo "======================================"
echo " CUIDEMONOS_IA - FLUJO EXPERIMENTAL"
echo "======================================"

echo "[1/6] Analisis exploratorio"
python 01_eda_msha.py

echo "[2/6] Preprocesamiento"
python 02_preprocesamiento_msha.py

echo "[3/6] Entrenamiento Machine Learning"
python 03_entrenamiento_ml.py

echo "[4/6] Entrenamiento Deep Learning"
python 04_entrenamiento_dl.py

echo "[5/6] Evaluacion final"
python 05_evaluacion_final.py

echo "[6/6] Explicabilidad SHAP"
python 06_explicabilidad_shap.py

echo "======================================"
echo " PROCESO COMPLETADO"
echo "======================================"
