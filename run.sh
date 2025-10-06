#!/bin/bash

# Script de ejecución para Red Neuronal Hopfield
# Autor: Aram Méndez
# Fecha: Octubre 2025

set -e  # Exit on error

echo "========================================="
echo "  RED NEURONAL HOPFIELD - SETUP"
echo "========================================="

# Colores para output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 1. Verificar Python
echo -e "\n${BLUE}[1/5]${NC} Verificando Python..."
if command -v python3 &> /dev/null; then
    PYTHON_CMD=python3
elif command -v python &> /dev/null; then
    PYTHON_CMD=python
else
    echo "❌ Python no encontrado. Instala Python 3.7+"
    exit 1
fi

PYTHON_VERSION=$($PYTHON_CMD --version)
echo "✓ $PYTHON_VERSION encontrado"

# 2. Crear entorno virtual si no existe
echo -e "\n${BLUE}[2/5]${NC} Configurando entorno virtual..."
if [ ! -d "venv" ]; then
    echo "Creando entorno virtual..."
    $PYTHON_CMD -m venv venv
    echo "✓ Entorno virtual creado"
else
    echo "✓ Entorno virtual ya existe"
fi

# 3. Activar entorno virtual
echo -e "\n${BLUE}[3/5]${NC} Activando entorno virtual..."
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
    # Windows
    source venv/Scripts/activate
else
    # Linux/Mac
    source venv/bin/activate
fi
echo "✓ Entorno activado"

# 4. Instalar dependencias
echo -e "\n${BLUE}[4/5]${NC} Instalando dependencias..."
pip install --upgrade pip -q
pip install numpy matplotlib -q
echo "✓ Dependencias instaladas (numpy, matplotlib)"

# 5. Ejecutar programa principal
echo -e "\n${BLUE}[5/5]${NC} Ejecutando programa..."
echo "========================================="
echo ""

$PYTHON_CMD main.py

# Mensaje final
echo ""
echo -e "${GREEN}=========================================${NC}"
echo -e "${GREEN}  ✓ EJECUCIÓN COMPLETADA${NC}"
echo -e "${GREEN}=========================================${NC}"
echo ""
echo "Archivos adicionales disponibles:"
echo "  • python train.py      - Entrenamiento básico"
echo "  • python visualize.py  - Visualizaciones gráficas"
echo ""