import numpy as np

class ValueIteration:
    def __init__(self, mdp, gamma=0.9, epsilon=1e-6, max_iterations=1000):
        self.mdp = mdp
        self.gamma = gamma
        self.epsilon = epsilon
        self.max_iterations = max_iterations
        
        # Inicialización: V_0(s) = 0 para todos los estados
        self.V = np.zeros(self.mdp.n_states)
        self.policy = np.zeros(self.mdp.n_states, dtype=int)
        
        # Para almacenar la historia de valores
        self.history = []
        
        # Matrices pre-calculadas para eficiencia
        self.T = None  # Matriz de transición
        self.R = None  # Matriz de recompensas
        
    def compute_action_value(self, state, action):
        q_value = 0.0
        
        for next_state in range(self.mdp.n_states):
            # Probabilidad de transición
            prob = self.T[state, action, next_state]
            
            if prob > 0:
                # Recompensa inmediata
                reward = self.R[state, action, next_state]
                
                # Valor futuro descontado
                future_value = self.gamma * self.V[next_state]
                
                # Acumular el valor esperado
                q_value += prob * (reward + future_value)
        
        return q_value
    
    def compute_action_values_vectorized(self, state):
        # Calcular el valor futuro descontado para cada siguiente estado
        future_values = self.gamma * self.V  # (n_states,)
        
        # Para cada acción, calcular el valor esperado
        q_values = np.zeros(self.mdp.n_actions)
        
        for action in range(self.mdp.n_actions):
            # Extraer las probabilidades de transición para esta acción
            transition_probs = self.T[state, action, :]  # (n_states,)
            
            # Extraer las recompensas para esta acción
            rewards = self.R[state, action, :]  # (n_states,)
            
            # Calcular Q(s,a) = Σ_{s'} T(s,a,s') * [R(s,a,s') + γ*V(s')]
            q_values[action] = np.sum(transition_probs * (rewards + future_values))
        
        return q_values
    
    def bellman_update(self):
        V_new = np.zeros(self.mdp.n_states)
        
        for state in range(self.mdp.n_states):
            # Si es un estado terminal, su valor es 0
            if self.mdp.is_terminal(state):
                V_new[state] = 0.0
            else:
                # Calcular Q(s,a) para todas las acciones
                q_values = self.compute_action_values_vectorized(state)
                
                # Tomar el máximo sobre las acciones
                V_new[state] = np.max(q_values)
        
        # Calcular el delta máximo (criterio de convergencia)
        delta = np.max(np.abs(V_new - self.V))
        
        # Actualizar los valores
        self.V = V_new.copy()
        
        return delta
    
    def run(self, verbose=True):
        # Pre-calcular las matrices de transición y recompensa para eficiencia
        if verbose:
            print("Construyendo matrices de transición y recompensa...")
        self.T = self.mdp.get_transition_matrix()
        self.R = self.mdp.get_reward_matrix()
        
        if verbose:
            print(f"\nIniciando Value Iteration:")
            print(f"  - Factor de descuento (γ): {self.gamma}")
            print(f"  - Umbral de convergencia (ε): {self.epsilon}")
            print(f"  - Max iteraciones: {self.max_iterations}")
            print("-" * 50)
        
        # Bucle principal
        for iteration in range(self.max_iterations):
            # Guardar valores actuales en el historial
            self.history.append(self.V.copy())
            
            # Realizar actualización de Bellman
            delta = self.bellman_update()
            
            if verbose and (iteration % 10 == 0 or delta < self.epsilon):
                print(f"Iteración {iteration:4d}: δ = {delta:.8f}")
            
            # Verificar convergencia
            if delta < self.epsilon:
                if verbose:
                    print("-" * 50)
                    print(f"✓ Convergencia alcanzada en {iteration + 1} iteraciones!")
                    print(f"  δ final = {delta:.10f} < ε = {self.epsilon}")
                break
        else:
            if verbose:
                print("-" * 50)
                print(f"⚠ Se alcanzó el máximo de iteraciones ({self.max_iterations})")
                print(f"  δ final = {delta:.10f}")
        
        # Extraer la política óptima
        self.extract_policy()
        
        return self.V, self.policy, iteration + 1
    
    def extract_policy(self):
        for state in range(self.mdp.n_states):
            if self.mdp.is_terminal(state):
                # En estados terminales, la acción no importa (usamos 0)
                self.policy[state] = 0
            else:
                # Calcular Q(s,a) para todas las acciones
                q_values = self.compute_action_values_vectorized(state)
                
                # Seleccionar la acción con mayor Q-valor
                self.policy[state] = np.argmax(q_values)
    
    def get_policy_matrix(self):
        policy_matrix = np.empty((self.mdp.grid_size, self.mdp.grid_size), dtype=object)
        
        for state in range(self.mdp.n_states):
            row, col = self.mdp.state_to_position(state)
            
            # Si es un estado terminal, mostrar el tipo de celda
            if state in self.mdp.holes:
                policy_matrix[row, col] = 'H'
            elif state == self.mdp.goal_state:
                policy_matrix[row, col] = 'G'
            else:
                # Mostrar la flecha de la acción óptima
                action = self.policy[state]
                policy_matrix[row, col] = self.mdp.action_symbols[action]
        
        return policy_matrix
    
    def get_value_matrix(self):
        value_matrix = np.zeros((self.mdp.grid_size, self.mdp.grid_size))
        
        for state in range(self.mdp.n_states):
            row, col = self.mdp.state_to_position(state)
            value_matrix[row, col] = self.V[state]
        
        return value_matrix
    
    def print_results(self):
        print("\n" + "=" * 60)
        print("RESULTADOS DE VALUE ITERATION")
        print("=" * 60)
        
        # Política óptima
        print("\nPOLÍTICA ÓPTIMA (Acciones):")
        print("-" * 40)
        policy_matrix = self.get_policy_matrix()
        for i, row in enumerate(policy_matrix):
            row_str = "  ".join(f"{cell:^3}" for cell in row)
            print(f"  {row_str}   (estados {i*4}-{i*4+3})")
        print("\n  Leyenda: ↑=Norte, ↓=Sur, →=Este, ←=Oeste")
        print("           H=Hole (agujero), G=Goal (meta)")
        
        # Valores de los estados
        print("\nVALORES DE LOS ESTADOS V*(s):")
        print("-" * 40)
        value_matrix = self.get_value_matrix()
        for i, row in enumerate(value_matrix):
            row_str = "  ".join(f"{val:6.3f}" for val in row)
            print(f"  {row_str}   (estados {i*4}-{i*4+3})")
        
        # Estadísticas
        print("\nESTADÍSTICAS:")
        print("-" * 40)
        non_terminal_values = [self.V[s] for s in range(self.mdp.n_states) 
                               if not self.mdp.is_terminal(s)]
        print(f"  Valor máximo (no terminal): {max(non_terminal_values):.6f}")
        print(f"  Valor mínimo (no terminal): {min(non_terminal_values):.6f}")
        print(f"  Valor promedio (no terminal): {np.mean(non_terminal_values):.6f}")
        print(f"  Valor del estado Start (0): {self.V[0]:.6f}")
        
        print("\n" + "=" * 60)
