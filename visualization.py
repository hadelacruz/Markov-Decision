import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

def plot_policy(mdp, policy_matrix, save_path=None):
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

def create_all_visualizations(mdp, vi_solver, save_dir=None):
    policy_matrix = vi_solver.get_policy_matrix()
    value_matrix = vi_solver.get_value_matrix()
    
    print("\n" + "="*60)
    print("GENERANDO VISUALIZACIONES (Task 2.2)")
    print("="*60)
    
    # 1. Política óptima (requerida)
    print("\n[1/2] Generando visualización de política óptima...")
    save_path1 = f"{save_dir}/policy.png" if save_dir else None
    plot_policy(mdp, policy_matrix, save_path1)
    
    # 2. Mapa de calor (requerida)
    print("\n[2/2] Generando mapa de calor de valores...")
    save_path2 = f"{save_dir}/value_heatmap.png" if save_dir else None
    plot_value_heatmap(mdp, value_matrix, save_path2)
    
    print("\n" + "="*60)
    print("✓ Visualizaciones requeridas generadas exitosamente!")
    print("="*60)
