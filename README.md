# 🧊 Frozen Lake - Value Iteration desde Cero

**Markov Decision Process**  

---

## 📋 Descripción

Implementación completa desde cero del entorno **Frozen Lake** y resolución del MDP usando el algoritmo de **Value Iteration**.

### Entorno Frozen Lake

Grid 4x4 donde un agente debe cruzar un lago congelado:

```
S F F F
F H F H
F F F H
H F F G
```

- **S**: Start (Inicio)
- **F**: Frozen (Camino seguro)
- **H**: Hole (Agujero - Recompensa 0, fin del episodio)
- **G**: Goal (Meta - Recompensa +1)

### Dinámica Estocástica 🧊

El hielo es resbaladizo:
- Solo **1/3** de probabilidad de moverse en la dirección deseada
- **1/3** de probabilidad de moverse a cada lado perpendicular
- Ejemplo: Al intentar ir Norte ↑ → puede terminar en Norte (1/3), Este (1/3) u Oeste (1/3)


---

## 📁 Estructura del Proyecto

```
Markov-Decision/
│
├── frozen_lake_mdp.py          # Clase del MDP (estados, acciones, transiciones)
├── value_iteration.py          # Algoritmo de Value Iteration
├── visualization.py            # Funciones de visualización
├── frozen_lake_analysis.ipynb  # Notebook interactivo completo
├── README.md                   # Este archivo
├── requirements.txt            # Dependencias
```

---

## 🔧 Instalación

### Requisitos
- Python 3.7 o superior
- Bibliotecas permitidas: `numpy`, `pandas`, `matplotlib`

### Instalar dependencias

```bash
pip install numpy pandas matplotlib jupyter
```

---

## 🚀 Uso

### Ejecutar el Notebook Interactivo

```bash
jupyter notebook frozen_lake_analysis.ipynb
```

---

## 📊 Resultados

### Política Óptima π*(s)

La política muestra la mejor acción (flecha) para cada estado:
- ↑ = Norte
- ↓ = Sur
- → = Este
- ← = Oeste

### Mapa de Calor de Valores V*(s)

**¿Qué celdas son las más valiosas?**

Los estados más valiosos son aquellos:
1. **Cercanos al Goal (G)**: Mayor probabilidad de éxito
2. **Alejados de agujeros (H)**: Menor riesgo
3. **Con rutas directas**: Menos pasos = menos descuento

### Convergencia

- El algoritmo converge en ~50-100 iteraciones (depende de γ y ε)
- La convergencia es exponencial
- Con γ=0.9, el valor del estado inicial es ~0.07

---

## 🧮 Ecuación de Bellman

El algoritmo usa la ecuación de Bellman para actualizar los valores:

```
V_{k+1}(s) = max_a Σ_{s'} T(s,a,s') [R(s,a,s') + γ·V_k(s')]
```

Donde:
- **V(s)**: Valor del estado s
- **T(s,a,s')**: Probabilidad de transición
- **R(s,a,s')**: Recompensa inmediata
- **γ**: Factor de descuento (0.9 según el task)

---

