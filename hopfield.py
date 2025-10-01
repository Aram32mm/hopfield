import numpy as np

class HopfieldNetwork:
    """Red Neuronal Hopfield para reconocimiento de patrones."""
    
    def __init__(self, size):
        """
        Args:
            size: Número de neuronas (N)
        """
        self.size = size
        self.weights = np.zeros((size, size))
        self.patterns = []
        
    def capacity(self):
        """Capacidad teórica: n ≈ N / (4 log N)"""
        return self.size / (4 * np.log(self.size))
    
    def train(self, patterns):
        """
        Entrena la red usando la regla de Hebb.
        
        Args:
            patterns: Lista de vectores bipolares [-1, 1]
        """
        self.patterns = [np.array(p).flatten() for p in patterns]
        n_patterns = len(self.patterns)
        
        # W_ij = (1/n) * Σ(p_i * p_j)
        self.weights = np.zeros((self.size, self.size))
        for pattern in self.patterns:
            self.weights += np.outer(pattern, pattern)
        
        self.weights /= n_patterns
        np.fill_diagonal(self.weights, 0)  # Sin auto-conexiones
        
        print(f"✓ Red entrenada con {n_patterns} patrones")
        print(f"  Capacidad teórica: {self.capacity():.2f} patrones")
        
    def energy(self, state):
        """
        Calcula la energía del estado.
        E = -0.5 * Σ(w_ij * s_i * s_j)
        """
        return -0.5 * state @ self.weights @ state
    
    def update_async(self, state, max_iter=100):
        """
        Actualización asíncrona (un neurón a la vez).
        
        Returns:
            state: Estado convergido
            iterations: Número de iteraciones
        """
        state = state.copy()
        
        for iteration in range(max_iter):
            old_state = state.copy()
            
            # Actualizar neuronas en orden aleatorio
            indices = np.random.permutation(self.size)
            for i in indices:
                activation = self.weights[i] @ state
                state[i] = 1 if activation >= 0 else -1
            
            # Verificar convergencia
            if np.array_equal(state, old_state):
                return state, iteration + 1
        
        return state, max_iter
    
    def update_sync(self, state, max_iter=100):
        """
        Actualización síncrona (todas las neuronas simultáneamente).
        
        Returns:
            state: Estado convergido
            iterations: Número de iteraciones
        """
        state = state.copy()
        
        for iteration in range(max_iter):
            activation = self.weights @ state
            new_state = np.where(activation >= 0, 1, -1)
            
            if np.array_equal(state, new_state):
                return state, iteration + 1
            
            state = new_state
        
        return state, max_iter
    
    def add_noise(self, pattern, noise_level=0.2):
        """
        Añade ruido aleatorio a un patrón.
        
        Args:
            pattern: Patrón original
            noise_level: Proporción de bits a voltear (0-1)
        """
        pattern = np.array(pattern).flatten().copy()
        n_flips = int(self.size * noise_level)
        flip_indices = np.random.choice(self.size, n_flips, replace=False)
        pattern[flip_indices] *= -1
        return pattern
    
    def recall(self, input_pattern, method='async', verbose=True):
        """
        Recupera un patrón desde un input (posiblemente ruidoso).
        
        Args:
            input_pattern: Patrón de entrada
            method: 'async' o 'sync'
            verbose: Mostrar información
        """
        state = np.array(input_pattern).flatten()
        
        if method == 'async':
            final_state, iters = self.update_async(state)
        else:
            final_state, iters = self.update_sync(state)
        
        if verbose:
            print(f"Convergió en {iters} iteraciones")
            print(f"Energía final: {self.energy(final_state):.2f}")
            
            # Verificar si coincide con algún patrón almacenado
            for idx, pattern in enumerate(self.patterns):
                if np.array_equal(final_state, pattern):
                    print(f"✓ Recuperó Patrón {idx + 1}")
                    break
            else:
                print("⚠ Estado espurio (no coincide con patrones)")
        
        return final_state
    
    def save(self, filename):
        """Guarda la red entrenada."""
        np.savez(filename, weights=self.weights, patterns=self.patterns)
        print(f"✓ Red guardada en {filename}")
    
    def load(self, filename):
        """Carga una red previamente entrenada."""
        data = np.load(filename, allow_pickle=True)
        self.weights = data['weights']
        self.patterns = data['patterns'].tolist()
        print(f"✓ Red cargada desde {filename}")
