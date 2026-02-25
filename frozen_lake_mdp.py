import numpy as np

class FrozenLakeMDP:
    def __init__(self):
        self.grid_size = 4
        self.n_states = 16  # 4x4 grid
        self.n_actions = 4  # N, S, E, W
        
        # Estados: 0 a 15
        self.states = np.arange(self.n_states)
        
        # Acciones: 0=North, 1=South, 2=East, 3=West
        self.actions = {'N': 0, 'S': 1, 'E': 2, 'W': 3}
        self.action_names = {0: 'N', 1: 'S', 2: 'E', 3: 'W'}
        self.action_symbols = {0: '↑', 1: '↓', 2: '→', 3: '←'}
        
        # Descripción del grid (como en OpenAI Gym)
        # S F F F
        # F H F H
        # F F F H
        # H F F G
        self.desc = np.array([
            ['S', 'F', 'F', 'F'],
            ['F', 'H', 'F', 'H'],
            ['F', 'F', 'F', 'H'],
            ['H', 'F', 'F', 'G']
        ])
        
        # Estados especiales
        self.start_state = 0
        self.goal_state = 15
        self.holes = {5, 7, 11, 12}  # Estados con agujeros
        self.terminal_states = self.holes.union({self.goal_state})
        
    def state_to_position(self, state):
        row = state // self.grid_size
        col = state % self.grid_size
        return row, col
    
    def position_to_state(self, row, col):
        return row * self.grid_size + col
    
    def get_next_position(self, state, action):
        row, col = self.state_to_position(state)
        
        # Movimientos: N, S, E, W
        if action == 0:  # North
            row = max(row - 1, 0)
        elif action == 1:  # South
            row = min(row + 1, self.grid_size - 1)
        elif action == 2:  # East
            col = min(col + 1, self.grid_size - 1)
        elif action == 3:  # West
            col = max(col - 1, 0)
            
        return row, col
    
    def get_perpendicular_actions(self, action):
        if action in [0, 1]:  # North o South
            return [2, 3]  # East, West
        else:  # East o West
            return [0, 1]  # North, South
    
    def transition_probability(self, state, action, next_state):
        # Si estamos en un estado terminal, nos quedamos ahí
        if state in self.terminal_states:
            if state == next_state:
                return 1.0
            else:
                return 0.0
        
        # Obtener todos los posibles resultados de la acción
        intended_row, intended_col = self.get_next_position(state, action)
        intended_next_state = self.position_to_state(intended_row, intended_col)
        
        # Acciones perpendiculares
        perp_actions = self.get_perpendicular_actions(action)
        perp_next_states = []
        for perp_action in perp_actions:
            perp_row, perp_col = self.get_next_position(state, perp_action)
            perp_next_states.append(self.position_to_state(perp_row, perp_col))
        
        # Calcular probabilidad
        prob = 0.0
        
        # 1/3 para la dirección deseada
        if next_state == intended_next_state:
            prob += 1/3
        
        # 1/3 para cada dirección perpendicular
        for perp_state in perp_next_states:
            if next_state == perp_state:
                prob += 1/3
        
        return prob
    
    def get_transition_matrix(self):
        T = np.zeros((self.n_states, self.n_actions, self.n_states))
        
        for s in range(self.n_states):
            for a in range(self.n_actions):
                for s_prime in range(self.n_states):
                    T[s, a, s_prime] = self.transition_probability(s, a, s_prime)
        
        return T
    
    def reward(self, state, action, next_state):
        # Recompensa +1 por llegar al goal
        if next_state == self.goal_state:
            return 1.0
        # Recompensa 0 por caer en un agujero o cualquier otra transición
        else:
            return 0.0
    
    def get_reward_matrix(self):
        R = np.zeros((self.n_states, self.n_actions, self.n_states))
        
        for s in range(self.n_states):
            for a in range(self.n_actions):
                for s_prime in range(self.n_states):
                    R[s, a, s_prime] = self.reward(s, a, s_prime)
        
        return R
    
    def is_terminal(self, state):
        return state in self.terminal_states
    
    def print_grid(self):
        print("Frozen Lake 4x4:")
        print("=" * 20)
        for i, row in enumerate(self.desc):
            row_str = " ".join(row)
            row_str += f"  (estados {i*4} a {i*4+3})"
            print(row_str)
        print("=" * 20)
        print("S: Start | F: Frozen | H: Hole | G: Goal")
        print(f"Start: {self.start_state} | Goal: {self.goal_state} | Holes: {sorted(self.holes)}")
