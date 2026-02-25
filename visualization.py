"""
Visualization Module - Visualización de resultados de Value Iteration
Este módulo proporciona funciones para visualizar la política óptima y los valores de los estados.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

def plot_policy(mdp, policy_matrix, save_path=None):
    """
    Visualiza la política óptima con flechas en un grid 4x4.
    
    Args:
        mdp: Objeto FrozenLakeMDP
        policy_matrix (ndarray): Matriz 4x4 con las acciones óptimas
        save_path (str, optional): Ruta para guardar la figura
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Configurar los límites y el aspecto del grid
    ax.set_xlim(-0.5, mdp.grid_size - 0.5)
    ax.set_ylim(-0.5, mdp.grid_size - 0.5)
    ax.set_aspect('equal')
    
    # Invertir el eje y para que (0,0) esté arriba a la izquierda
    ax.invert_yaxis()
    
    # Colores para las celdas
    color_map = {
        'S': '#90EE90',  # Verde claro para Start
        'F': '#E0E0E0',  # Gris claro para Frozen
        'H': '#FFA07A',  # Rojo claro para Hole
        'G': '#FFD700'   # Dorado para Goal
    }
    
    # Dibujar el grid
    for i in range(mdp.grid_size):
        for j in range(mdp.grid_size):
            state = mdp.position_to_state(i, j)
            cell_type = mdp.desc[i, j]
            
            # Dibujar el rectángulo de la celda
            rect = mpatches.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                     linewidth=2, edgecolor='black',
                                     facecolor=color_map[cell_type])
            ax.add_patch(rect)
            
            # Agregar el símbolo de la acción o el tipo de celda
            symbol = policy_matrix[i, j]
            
            # Tamaño de fuente basado en el tipo de símbolo
            if symbol in ['H', 'G']:
                fontsize = 40
                fontweight = 'bold'
                color = 'darkred' if symbol == 'H' else 'darkgreen'
            else:
                fontsize = 60
                fontweight = 'normal'
                color = 'blue'
            
            ax.text(j, i, symbol, ha='center', va='center',
                   fontsize=fontsize, fontweight=fontweight, color=color)
            
            # Agregar número de estado en la esquina
            ax.text(j - 0.4, i - 0.4, str(state), ha='left', va='top',
                   fontsize=10, color='gray')
    
    # Configurar el grid
    ax.set_xticks(range(mdp.grid_size))
    ax.set_yticks(range(mdp.grid_size))
    ax.grid(True, linewidth=2, color='black')
    
    # Títulos y etiquetas
    ax.set_title('Frozen Lake - Política Óptima π*(s)\n' +
                '(Acción óptima para cada estado)',
                fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Columna', fontsize=12)
    ax.set_ylabel('Fila', fontsize=12)
    
    # Leyenda
    legend_elements = [
        mpatches.Patch(facecolor=color_map['S'], edgecolor='black', label='S: Start'),
        mpatches.Patch(facecolor=color_map['F'], edgecolor='black', label='F: Frozen (seguro)'),
        mpatches.Patch(facecolor=color_map['H'], edgecolor='black', label='H: Hole (agujero)'),
        mpatches.Patch(facecolor=color_map['G'], edgecolor='black', label='G: Goal (meta)')
    ]
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.05, 1),
             fontsize=11, frameon=True, shadow=True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figura guardada en: {save_path}")
    
    plt.show()

def plot_value_heatmap(mdp, value_matrix, save_path=None):
    """
    Crea un mapa de calor de los valores V(s) de los estados.
    
    Args:
        mdp: Objeto FrozenLakeMDP
        value_matrix (ndarray): Matriz 4x4 con los valores de los estados
        save_path (str, optional): Ruta para guardar la figura
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Crear un colormap personalizado (de azul a rojo, pasando por verde y amarillo)
    colors = ['#08519c', '#3182bd', '#6baed6', '#9ecae1', '#c6dbef',
              '#fee5d9', '#fcae91', '#fb6a4a', '#de2d26', '#a50f15']
    n_bins = 100
    cmap = LinearSegmentedColormap.from_list('custom', colors, N=n_bins)
    
    # Crear el heatmap
    im = ax.imshow(value_matrix, cmap=cmap, aspect='auto', interpolation='nearest')
    
    # Agregar una barra de color
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Valor V(s)', rotation=270, labelpad=25, fontsize=12, fontweight='bold')
    
    # Configurar los ticks
    ax.set_xticks(range(mdp.grid_size))
    ax.set_yticks(range(mdp.grid_size))
    ax.set_xticklabels(range(mdp.grid_size))
    ax.set_yticklabels(range(mdp.grid_size))
    
    # Agregar los valores numéricos en cada celda
    for i in range(mdp.grid_size):
        for j in range(mdp.grid_size):
            state = mdp.position_to_state(i, j)
            cell_type = mdp.desc[i, j]
            value = value_matrix[i, j]
            
            # Color del texto basado en el valor (negro para valores bajos, blanco para altos)
            text_color = 'white' if value > value_matrix.max() * 0.5 else 'black'
            
            # Texto principal: valor
            ax.text(j, i, f'{value:.3f}', ha='center', va='center',
                   color=text_color, fontsize=14, fontweight='bold')
            
            # Texto secundario: tipo de celda y estado
            annotation = f'{cell_type} (s={state})'
            ax.text(j, i + 0.35, annotation, ha='center', va='center',
                   color=text_color, fontsize=8, style='italic')
    
    # Títulos y etiquetas
    ax.set_title('Frozen Lake - Mapa de Calor de Valores V*(s)\n' +
                 '(¿Qué celdas son las más valiosas?)',
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Columna', fontsize=12)
    ax.set_ylabel('Fila', fontsize=12)
    
    # Grid
    ax.set_xticks(np.arange(mdp.grid_size) - 0.5, minor=True)
    ax.set_yticks(np.arange(mdp.grid_size) - 0.5, minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=2)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figura guardada en: {save_path}")
    
    plt.show()

def plot_convergence(history, save_path=None):
    """
    Visualiza la convergencia del algoritmo de Value Iteration.
    
    Args:
        history (list): Lista de vectores V en cada iteración
        save_path (str, optional): Ruta para guardar la figura
    """
    if not history:
        print("No hay historial de convergencia disponible.")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Convertir historia a array
    history_array = np.array(history)
    n_iterations = len(history)
    n_states = history_array.shape[1]
    
    # 1. Evolución de valores por estado
    ax1 = axes[0, 0]
    for state in range(min(n_states, 8)):  # Mostrar solo algunos estados para claridad
        ax1.plot(history_array[:, state], label=f'Estado {state}', linewidth=2)
    ax1.set_xlabel('Iteración', fontsize=11)
    ax1.set_ylabel('Valor V(s)', fontsize=11)
    ax1.set_title('Evolución de Valores por Estado', fontsize=13, fontweight='bold')
    ax1.legend(loc='best', fontsize=9, ncol=2)
    ax1.grid(True, alpha=0.3)
    
    # 2. Valor máximo y promedio a lo largo del tiempo
    ax2 = axes[0, 1]
    max_values = np.max(history_array, axis=1)
    mean_values = np.mean(history_array, axis=1)
    ax2.plot(max_values, label='Valor Máximo', linewidth=2, color='red')
    ax2.plot(mean_values, label='Valor Promedio', linewidth=2, color='blue')
    ax2.set_xlabel('Iteración', fontsize=11)
    ax2.set_ylabel('Valor', fontsize=11)
    ax2.set_title('Valores Máximo y Promedio', fontsize=13, fontweight='bold')
    ax2.legend(loc='best', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 3. Delta (cambio) entre iteraciones
    ax3 = axes[1, 0]
    if n_iterations > 1:
        deltas = [np.max(np.abs(history_array[i] - history_array[i-1])) 
                  for i in range(1, n_iterations)]
        ax3.semilogy(deltas, linewidth=2, color='green')
        ax3.axhline(y=1e-6, color='r', linestyle='--', linewidth=2, label='ε = 1e-6')
        ax3.set_xlabel('Iteración', fontsize=11)
        ax3.set_ylabel('δ = max|V_k - V_{k-1}|', fontsize=11)
        ax3.set_title('Convergencia (escala logarítmica)', fontsize=13, fontweight='bold')
        ax3.legend(loc='best', fontsize=10)
        ax3.grid(True, alpha=0.3, which='both')
    
    # 4. Distribución final de valores
    ax4 = axes[1, 1]
    final_values = history_array[-1]
    ax4.bar(range(n_states), final_values, color='steelblue', edgecolor='black', linewidth=1.5)
    ax4.set_xlabel('Estado', fontsize=11)
    ax4.set_ylabel('Valor Final V*(s)', fontsize=11)
    ax4.set_title('Distribución Final de Valores', fontsize=13, fontweight='bold')
    ax4.set_xticks(range(n_states))
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Análisis de Convergencia de Value Iteration', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figura guardada en: {save_path}")
    
    plt.show()

def plot_combined_results(mdp, policy_matrix, value_matrix, save_path=None):
    """
    Crea una visualización combinada de la política y los valores.
    
    Args:
        mdp: Objeto FrozenLakeMDP
        policy_matrix (ndarray): Matriz 4x4 con las acciones óptimas
        value_matrix (ndarray): Matriz 4x4 con los valores de los estados
        save_path (str, optional): Ruta para guardar la figura
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    # === Primera subfigura: Política ===
    ax1 = axes[0]
    ax1.set_xlim(-0.5, mdp.grid_size - 0.5)
    ax1.set_ylim(-0.5, mdp.grid_size - 0.5)
    ax1.set_aspect('equal')
    ax1.invert_yaxis()
    
    color_map = {
        'S': '#90EE90', 'F': '#E0E0E0', 'H': '#FFA07A', 'G': '#FFD700'
    }
    
    for i in range(mdp.grid_size):
        for j in range(mdp.grid_size):
            state = mdp.position_to_state(i, j)
            cell_type = mdp.desc[i, j]
            
            rect = mpatches.Rectangle((j - 0.5, i - 0.5), 1, 1, linewidth=2,
                                     edgecolor='black', facecolor=color_map[cell_type])
            ax1.add_patch(rect)
            
            symbol = policy_matrix[i, j]
            if symbol in ['H', 'G']:
                fontsize, color = 30, 'darkred' if symbol == 'H' else 'darkgreen'
            else:
                fontsize, color = 50, 'blue'
            
            ax1.text(j, i, symbol, ha='center', va='center',
                    fontsize=fontsize, fontweight='bold', color=color)
            ax1.text(j - 0.4, i - 0.4, str(state), ha='left', va='top',
                    fontsize=9, color='gray')
    
    ax1.set_xticks(range(mdp.grid_size))
    ax1.set_yticks(range(mdp.grid_size))
    ax1.grid(True, linewidth=2, color='black')
    ax1.set_title('Política Óptima π*(s)', fontsize=14, fontweight='bold', pad=15)
    
    # === Segunda subfigura: Mapa de calor ===
    ax2 = axes[1]
    
    colors = ['#08519c', '#3182bd', '#6baed6', '#c6dbef', '#fee5d9', 
              '#fcae91', '#fb6a4a', '#de2d26']
    cmap = LinearSegmentedColormap.from_list('custom', colors, N=100)
    
    im = ax2.imshow(value_matrix, cmap=cmap, aspect='auto', interpolation='nearest')
    cbar = plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label('Valor V(s)', rotation=270, labelpad=20, fontsize=11, fontweight='bold')
    
    ax2.set_xticks(range(mdp.grid_size))
    ax2.set_yticks(range(mdp.grid_size))
    
    for i in range(mdp.grid_size):
        for j in range(mdp.grid_size):
            value = value_matrix[i, j]
            text_color = 'white' if value > value_matrix.max() * 0.5 else 'black'
            ax2.text(j, i, f'{value:.3f}', ha='center', va='center',
                    color=text_color, fontsize=12, fontweight='bold')
    
    ax2.set_xticks(np.arange(mdp.grid_size) - 0.5, minor=True)
    ax2.set_yticks(np.arange(mdp.grid_size) - 0.5, minor=True)
    ax2.grid(which='minor', color='black', linestyle='-', linewidth=2)
    ax2.set_title('Mapa de Calor V*(s)', fontsize=14, fontweight='bold', pad=15)
    
    plt.suptitle('Frozen Lake - Resultados de Value Iteration (γ=0.9)', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figura guardada en: {save_path}")
    
    plt.show()

def create_all_visualizations(mdp, vi_solver, save_dir=None):
    """
    Crea todas las visualizaciones posibles.
    
    Args:
        mdp: Objeto FrozenLakeMDP
        vi_solver: Objeto ValueIteration con resultados
        save_dir (str, optional): Directorio para guardar las figuras
    """
    policy_matrix = vi_solver.get_policy_matrix()
    value_matrix = vi_solver.get_value_matrix()
    
    print("\n" + "="*60)
    print("GENERANDO VISUALIZACIONES")
    print("="*60)
    
    # 1. Política óptima
    print("\n[1/4] Generando visualización de política óptima...")
    save_path1 = f"{save_dir}/policy.png" if save_dir else None
    plot_policy(mdp, policy_matrix, save_path1)
    
    # 2. Mapa de calor
    print("\n[2/4] Generando mapa de calor de valores...")
    save_path2 = f"{save_dir}/value_heatmap.png" if save_dir else None
    plot_value_heatmap(mdp, value_matrix, save_path2)
    
    # 3. Convergencia
    print("\n[3/4] Generando análisis de convergencia...")
    save_path3 = f"{save_dir}/convergence.png" if save_dir else None
    plot_convergence(vi_solver.history, save_path3)
    
    # 4. Combinada
    print("\n[4/4] Generando visualización combinada...")
    save_path4 = f"{save_dir}/combined_results.png" if save_dir else None
    plot_combined_results(mdp, policy_matrix, value_matrix, save_path4)
    
    print("\n" + "="*60)
    print("✓ Todas las visualizaciones generadas exitosamente!")
    print("="*60)
