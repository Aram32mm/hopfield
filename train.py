"""Script de entrenamiento y prueba de la red Hopfield."""
import numpy as np
from hopfield import HopfieldNetwork
from patterns import get_patterns, draw_pattern

def main():
    # Configuración
    SIZE = 25  # 5x5
    
    # Seleccionar patrones para entrenar (máximo 2 recomendado)
    pattern_names = ['cruz', 'diagonal']
    patterns = get_patterns(pattern_names)
    
    print("="*50)
    print("RED NEURONAL HOPFIELD")
    print("="*50)
    
    # Mostrar patrones
    print("\nPatrones de entrenamiento:")
    for i, (name, pattern) in enumerate(zip(pattern_names, patterns)):
        print(f"\nPatrón {i+1}: {name}")
        draw_pattern(pattern)
    
    # Crear y entrenar red
    print("\n" + "="*50)
    network = HopfieldNetwork(SIZE)
    network.train(patterns)
    
    # Prueba 1: Recuperación con ruido
    print("\n" + "="*50)
    print("PRUEBA 1: Recuperación con ruido (20%)")
    print("="*50)
    
    test_pattern = network.add_noise(patterns[0], noise_level=0.2)
    
    print("\nPatrón con ruido:")
    draw_pattern(test_pattern)
    
    print("\nRecuperando...")
    recovered = network.recall(test_pattern, method='async')
    
    print("\nPatrón recuperado:")
    draw_pattern(recovered)
    
    # Prueba 2: Diferentes niveles de ruido
    print("\n" + "="*50)
    print("PRUEBA 2: Robustez a diferentes niveles de ruido")
    print("="*50)
    
    noise_levels = [0.1, 0.2, 0.3, 0.4, 0.5]
    for noise in noise_levels:
        noisy = network.add_noise(patterns[1], noise_level=noise)
        recovered = network.recall(noisy, method='async', verbose=False)
        
        # Verificar recuperación exitosa
        success = np.array_equal(recovered, patterns[1].flatten())
        status = "✓" if success else "✗"
        print(f"Ruido {int(noise*100)}%: {status}")
    
    # Guardar red entrenada
    network.save('hopfield_model.npz')

if __name__ == '__main__':
    main()
