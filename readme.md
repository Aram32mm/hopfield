# Red Neuronal Hopfield - Actividad 2.2

Implementación de Red Neuronal Hopfield para reconocimiento de patrones.

## Ejecución

```bash
chmod +x run.sh
./run.sh
```

O manualmente:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac (Windows: venv\Scripts\activate)
pip install numpy matplotlib
python main.py
```

## Estructura

```
├── main.py          # ⭐ Entry point (ejecutar este)
├── hopfield.py      # Implementación de la red
├── patterns.py      # Patrones 5x5 predefinidos
├── train.py         # Entrenamiento básico
├── visualize.py     # Gráficas (opcional)
└── run.sh           # Script automatizado
```

## Tests Implementados

**Test 1 (50%)**: Recupera patrones conocidos con ruido
- Entrena: CRUZ y DIAGONAL
- Prueba: 20%, 30%, 40% de ruido
- Criterio: ≥80% de recuperación exitosa

**Test 2 (50%)**: Converge patrones desconocidos al más similar
- Presenta: CUADRADO, T, RANDOM (no entrenados)
- Criterio: Convergencia a estado estable

## Uso Programático

```python
from hopfield import HopfieldNetwork
from patterns import get_patterns

# Crear y entrenar
net = HopfieldNetwork(25)
patterns = get_patterns(['cruz', 'diagonal'])
net.train(patterns)

# Recuperar con ruido
noisy = net.add_noise(patterns[0], noise_level=0.3)
recovered = net.recall(noisy)
```

## Patrones Disponibles

`'cruz'`, `'diagonal'`, `'cuadrado'`, `'l'`, `'t'`, `'x'`

## Capacidad Teórica

Fórmula: **n ≈ N / (4 log N)**

- N = 25 neuronas → Capacidad ~2.3 patrones
- Recomendado: Entrenar con ≤2 patrones

## Visualizaciones (Opcional)

```bash
python visualize.py
```

Genera: matriz de pesos, proceso de recuperación, curva de robustez.