"""
Entry point principal para la Red Neuronal Hopfield
Demuestra recuperación de patrones conocidos y desconocidos
"""
import numpy as np
from hopfield import HopfieldNetwork
from patterns import get_patterns, draw_pattern, PATTERNS_5X5

def test_known_patterns():
    """Test: Recuperar patrones conocidos con ruido"""
    print("="*60)
    print("TEST 1: RECUPERACIÓN DE PATRONES CONOCIDOS")
    print("="*60)
    
    # Entrenar con 2 patrones (dentro de capacidad teórica)
    pattern_names = ['cruz', 'diagonal']
    patterns = get_patterns(pattern_names)
    
    network = HopfieldNetwork(25)
    network.train(patterns)
    
    success_count = 0
    total_tests = len(patterns) * 3  # 3 niveles de ruido por patrón
    
    for idx, (name, pattern) in enumerate(zip(pattern_names, patterns)):
        print(f"\n--- Patrón: {name.upper()} ---")
        draw_pattern(pattern)
        
        for noise_level in [0.2, 0.3, 0.4]:
            print(f"\nRuido: {int(noise_level*100)}%")
            noisy = network.add_noise(pattern, noise_level)
            recovered = network.recall(noisy, method='async', verbose=False)
            
            if np.array_equal(recovered, pattern.flatten()):
                print("✓ Recuperación exitosa")
                success_count += 1
            else:
                print("✗ Falló recuperación")
    
    print(f"\n{'='*60}")
    print(f"RESULTADO: {success_count}/{total_tests} exitosos")
    print(f"Tasa de éxito: {success_count/total_tests*100:.1f}%")
    print(f"{'='*60}\n")
    
    return network

def test_unknown_patterns(network):
    """Test: Recuperar patrones no existentes (debe converger al más parecido)"""
    print("="*60)
    print("TEST 2: RECUPERACIÓN DE PATRONES DESCONOCIDOS")
    print("="*60)
    print("La red debe converger al patrón almacenado más similar\n")
    
    # Crear patrones no entrenados
    unknown_patterns = {
        'cuadrado': get_patterns(['cuadrado'])[0],
        't': get_patterns(['t'])[0],
        'random': np.random.choice([-1, 1], 25)
    }
    
    for name, pattern in unknown_patterns.items():
        print(f"\n--- Patrón desconocido: {name.upper()} ---")
        draw_pattern(pattern)
        
        print("\nRecuperando...")
        recovered = network.recall(pattern, method='async', verbose=True)
        
        print("\nPatrón recuperado:")
        draw_pattern(recovered)
        
        # Calcular similitud con patrones almacenados
        print("\nSimilitud con patrones entrenados:")
        for idx, stored in enumerate(network.patterns):
            similarity = np.mean(recovered == stored) * 100
            print(f"  Patrón {idx+1}: {similarity:.1f}%")
        print()

def demo_capacity():
    """Demostración de la capacidad teórica de la red"""
    print("="*60)
    print("DEMO: CAPACIDAD TEÓRICA DE LA RED")
    print("="*60)
    
    size = 25
    network = HopfieldNetwork(size)
    capacity = network.capacity()
    
    print(f"\nNeuronas (N): {size}")
    print(f"Capacidad teórica: {capacity:.2f} patrones")
    print(f"Recomendación: Entrenar con ≤ {int(capacity)} patrones\n")
    
    # Test con diferentes cantidades de patrones
    all_patterns = list(PATTERNS_5X5.values())
    
    for n_patterns in [2, 3, 4]:
        print(f"\n--- Entrenando con {n_patterns} patrones ---")
        test_patterns = all_patterns[:n_patterns]
        
        net = HopfieldNetwork(25)
        net.train(test_patterns)
        
        # Test de recuperación
        successes = 0
        for pattern in test_patterns:
            noisy = net.add_noise(pattern, 0.3)
            recovered = net.recall(noisy, verbose=False)
            if np.array_equal(recovered, pattern.flatten()):
                successes += 1
        
        rate = successes / n_patterns * 100
        print(f"Tasa de recuperación: {rate:.1f}%")
        
        if n_patterns > capacity:
            print("⚠ Excede capacidad teórica (posibles estados espurios)")

def main():
    """Entry point principal"""
    print("\n" + "█"*60)
    print("█" + " "*58 + "█")
    print("█" + " "*15 + "RED NEURONAL HOPFIELD" + " "*22 + "█")
    print("█" + " "*12 + "Reconocimiento de Patrones" + " "*19 + "█")
    print("█" + " "*58 + "█")
    print("█"*60 + "\n")
    
    # Test 1: Patrones conocidos (50%)
    network = test_known_patterns()
    
    input("\nPresiona ENTER para continuar al Test 2...")
    
    # Test 2: Patrones desconocidos (50%)
    test_unknown_patterns(network)
    
    input("\nPresiona ENTER para ver demo de capacidad...")
    
    # Demo adicional
    demo_capacity()
    
    print("\n" + "="*60)
    print("EVALUACIÓN COMPLETADA")
    print("="*60)
    print("✓ Test 1: Recuperación de patrones conocidos (50%)")
    print("✓ Test 2: Recuperación de patrones desconocidos (50%)")
    print("="*60 + "\n")

if __name__ == '__main__':
    main()