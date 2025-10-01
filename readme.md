# 1. Crear estructura
mkdir hopfield-network
cd hopfield-network

# 2. Crear entorno virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 3. Instalar dependencias
pip install numpy matplotlib

# Entrenar y probar
python train.py

# Visualizaciones gráficas
python visualize.py

# Uso interactivo
python
>>> from hopfield import HopfieldNetwork
>>> from patterns import get_patterns
>>> patterns = get_patterns(['cruz', 'diagonal'])
>>> net = HopfieldNetwork(25)
>>> net.train(patterns)
>>> noisy = net.add_noise(patterns[0], 0.2)
>>> recovered = net.recall(noisy)