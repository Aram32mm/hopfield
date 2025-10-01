"""Visualización gráfica de patrones y recuperación."""
import numpy as np
import matplotlib.pyplot as plt
from hopfield import HopfieldNetwork
from patterns import get_patterns

def visualize_pattern(pattern, title="Pattern", size=5):
    """Muestra un patrón como imagen"""
    pattern = pattern.reshape(size, size)
    plt.imshow(pattern, cmap='gray', vmin=-1, vmax=1)
    plt.title(title)
    plt.axis('off')

def visualize_recovery(network, pattern_idx, noise_level=0.2, size=5):
    """Visualiza el proceso de recuperación"""
    original = network.patterns[pattern_idx].reshape(size, size)
    noisy = network.add_noise(network.patterns[pattern_idx], noise_level)
    recovered = network.recall(noisy, verbose=False).reshape(size, size)
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    axes[0].imshow(original, cmap='gray', vmin=-1, vmax=1)
    axes[0].set_title('Original')
    axes[0].axis('off')
    
    axes[1].imshow(noisy.reshape(size, size), cmap='gray', vmin=-1, vmax=1)
    axes[1].set_title(f'Con Ruido ({int(noise_level*100)}%)')
    axes[1].axis('off')
    
    axes[2].imshow(recovered, cmap='gray', vmin=-1, vmax=1)
    axes[2].set_title('Recuperado')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.show()

def visualize_weight_matrix(network):
    """Visualiza la matriz de pesos"""
    plt.figure(figsize=(8, 8))
    plt.imshow(network.weights, cmap='RdBu', vmin=-1, vmax=1)
    plt.colorbar(label='Peso')
    plt.title('Matriz de Pesos W')
    plt.xlabel('Neurona j')
    plt.ylabel('Neurona i')
    plt.tight_layout()
    plt.show()

def test_noise_robustness(network, pattern_idx, max_noise=0.6):
    """Prueba robustez a diferentes niveles de ruido"""
    noise_levels = np.linspace(0, max_noise, 13)
    success_rate = []
    
    original = network.patterns[pattern_idx]
    
    for noise in noise_levels:
        successes = 0
        trials = 20
        
        for _ in range(trials):
            noisy = network.add_noise(original, noise)
            recovered = network.recall(noisy, verbose=False)
            if np.array_equal(recovered, original):
                successes += 1
        
        success_rate.append(successes / trials * 100)
    
    plt.figure(figsize=(10, 6))
    plt.plot(noise_levels * 100, success_rate, 'b-o', linewidth=2)
    plt.xlabel('Nivel de Ruido (%)', fontsize=12)
    plt.ylabel('Tasa de Recuperación (%)', fontsize=12)
    plt.title('Robustez a Ruido', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.xlim([0, max_noise * 100])
    plt.ylim([0, 105])
    plt.tight_layout()
    plt.show()

def main():
    # Entrenar red
    patterns = get_patterns(['cruz', 'diagonal'])
    network = HopfieldNetwork(25)
    network.train(patterns)
    
    # Visualizaciones
    print("Mostrando visualizaciones...")
    
    # 1. Matriz de pesos
    visualize_weight_matrix(network)
    
    # 2. Recuperación de patrón
    visualize_recovery(network, pattern_idx=0, noise_level=0.3)
    
    # 3. Curva de robustez
    test_noise_robustness(network, pattern_idx=0, max_noise=0.6)

if __name__ == '__main__':
    main()
