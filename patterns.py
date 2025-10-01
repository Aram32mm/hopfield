"""Patrones predefinidos para entrenar la red Hopfield."""
import numpy as np

def to_bipolar(pattern):
    """Convierte 0/1 a -1/1"""
    return np.where(np.array(pattern) == 0, -1, 1)

# Patrones 5x5
CRUZ = to_bipolar([
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [1, 1, 1, 1, 1],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0]
])

DIAGONAL = to_bipolar([
    [1, 0, 0, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 0, 1, 0],
    [0, 0, 0, 0, 1]
])

CUADRADO = to_bipolar([
    [1, 1, 1, 1, 1],
    [1, 0, 0, 0, 1],
    [1, 0, 0, 0, 1],
    [1, 0, 0, 0, 1],
    [1, 1, 1, 1, 1]
])

L_SHAPE = to_bipolar([
    [1, 0, 0, 0, 0],
    [1, 0, 0, 0, 0],
    [1, 0, 0, 0, 0],
    [1, 0, 0, 0, 0],
    [1, 1, 1, 1, 1]
])

T_SHAPE = to_bipolar([
    [1, 1, 1, 1, 1],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0]
])

X_SHAPE = to_bipolar([
    [1, 0, 0, 0, 1],
    [0, 1, 0, 1, 0],
    [0, 0, 1, 0, 0],
    [0, 1, 0, 1, 0],
    [1, 0, 0, 0, 1]
])

# Colección de patrones
PATTERNS_5X5 = {
    'cruz': CRUZ,
    'diagonal': DIAGONAL,
    'cuadrado': CUADRADO,
    'l': L_SHAPE,
    't': T_SHAPE,
    'x': X_SHAPE
}

def get_patterns(names):
    """
    Obtiene patrones por nombre.
    
    Args:
        names: Lista de nombres o 'all'
    
    Returns:
        Lista de patrones
    """
    if names == 'all':
        return list(PATTERNS_5X5.values())
    return [PATTERNS_5X5[name] for name in names]

def create_random_pattern(size=5):
    """Genera patrón aleatorio"""
    return np.random.choice([-1, 1], size=(size, size))

def draw_pattern(pattern, size=5):
    """Visualiza un patrón en terminal"""
    pattern = pattern.reshape(size, size)
    for row in pattern:
        print(''.join(['█' if val == 1 else '·' for val in row]))
