import numpy as np
import matplotlib.pyplot as plt
import heapq

# Define the Cell class for A* algorithm
class Cell:
    def __init__(self):
        self.parent_i = 0  # Parent cell's row index
        self.parent_j = 0  # Parent cell's column index
        self.f = float('inf')  # Total cost of the cell (g + h)
        self.g = float('inf')  # Cost from start to this cell
        self.h = 1  # Heuristic cost from this cell to destination


class BusquedaMotor:
    """
    Simula la búsqueda del punto de montaje en el block del motor.
    Implementa búsqueda exhaustiva (DFS) y búsqueda heurística (A*).
    """
    
    def __init__(self, size=10):
        self.size = size
        self.superficie = np.zeros((size, size))
        self.pos_inicial = None  # Posición B
        self.pos_objetivo = None  # Posición A
        self.trayectoria = []
        self.delta_h = 1  # Incremento de movimiento
        
    def generar_superficie(self, pos_inicial, pos_objetivo):
        """
        Genera una superficie con el anillo prominente del block.
        pos_inicial: tupla (fila, columna) - Posición B teórica
        pos_objetivo: tupla (fila, columna) - Posición A real del punto de montaje
        """
        self.pos_inicial = pos_inicial
        self.pos_objetivo = pos_objetivo
        
        # Crear relieve del anillo prominente alrededor del punto A
        fila_a, col_a = pos_objetivo
        for i in range(self.size):
            for j in range(self.size):
                # Distancia al centro del anillo (punto A)
                dist = np.sqrt((i - fila_a)**2 + (j - col_a)**2)
                
                # Crear anillo prominente (valor alto cerca de A)
                if dist < 1:  # Centro del anillo (punto de montaje)
                    self.superficie[i, j] = 10
                elif dist < 2.5:  # Anillo prominente
                    self.superficie[i, j] = 8
                elif dist < 3.5:
                    self.superficie[i, j] = 5
                elif dist < 4.5:
                    self.superficie[i, j] = 3
                else:
                    self.superficie[i, j] = 1  # Superficie base
        
        return self.superficie
    
    def is_valid(self, row, col):
        """Verifica si una celda está dentro de los límites"""
        return (row >= 0) and (row < self.size) and (col >= 0) and (col < self.size)
    
    def is_destination(self, row, col):
        """Verifica si la posición actual es el punto de montaje"""
        return self.superficie[row, col] >= 10
    
    def calculate_h_value(self, row, col):
        """
        Calcula el valor heurístico usando la distancia euclidiana 
        Y el relieve de la superficie.
        A menor distancia y mayor altura, mejor valor heurístico (menor h).
        """
        dest = self.pos_objetivo
        # Distancia euclidiana al objetivo
        dist_euclidiana = ((row - dest[0]) ** 2 + (col - dest[1]) ** 2) ** 0.5
        
        # Factor del relieve: a mayor altura, menor penalización
        # Invertimos el relieve para que valores altos den menor h
        factor_relieve = 1.0 / (self.superficie[row, col] + 0.1)
        
        # Combinamos ambos: distancia ponderada por el relieve
        h = dist_euclidiana * factor_relieve
        
        return h
    
    def busqueda_profundidad(self):
        """
        Búsqueda en profundidad (DFS): explora completamente hacia la derecha,
        baja un nivel y continúa explorando. Luego hace lo mismo hacia la izquierda.
        """
        print("=== BÚSQUEDA EN PROFUNDIDAD (DFS) ===")
        self.trayectoria = []
        fila_b, col_b = self.pos_inicial
        intentos = 0
        visitados = set()
        
        # Pila para DFS (fila, columna, dirección)
        pila = [(fila_b, col_b, 1)]  # Comenzar explorando hacia la derecha
        
        print(f"Iniciando desde posición B{self.pos_inicial}")
        
        while pila:
            fila_actual, col_actual, direccion = pila.pop()
            
            # Verificar si está dentro de los límites
            if not self.is_valid(fila_actual, col_actual):
                continue
            
            # Verificar si ya fue visitado
            if (fila_actual, col_actual) in visitados:
                continue
            
            visitados.add((fila_actual, col_actual))
            intentos += 1
            self.trayectoria.append((fila_actual, col_actual))
            
            print(f"  Intento {intentos}: Palpando ({fila_actual}, {col_actual}) - Valor: {self.superficie[fila_actual, col_actual]:.2f}")
            
            # Verificar si encontramos el punto de montaje
            if self.is_destination(fila_actual, col_actual):
                print(f"✓ PUNTO DE MONTAJE ENCONTRADO en ({fila_actual}, {col_actual}) después de {intentos} intentos")
                return self.trayectoria, intentos
            
            # Estrategia DFS: explorar en profundidad
            if direccion == 1:  # Explorando hacia la derecha
                # 1. Continuar hacia la derecha (profundidad)
                pila.append((fila_actual, col_actual + self.delta_h, 1))
                # 2. Bajar un nivel
                pila.append((fila_actual + self.delta_h, col_actual, 1))
                # 3. Subir un nivel
                pila.append((fila_actual - self.delta_h, col_actual, 1))
                
            elif direccion == -1:  # Explorando hacia la izquierda
                # 1. Continuar hacia la izquierda (profundidad)
                pila.append((fila_actual, col_actual - self.delta_h, -1))
                # 2. Bajar un nivel
                pila.append((fila_actual + self.delta_h, col_actual, -1))
                # 3. Subir un nivel
                pila.append((fila_actual - self.delta_h, col_actual, -1))
            
            # Si agotamos la exploración hacia la derecha, comenzar hacia la izquierda
            if direccion == 1 and col_actual + self.delta_h >= self.size:
                pila.append((fila_b, col_b - self.delta_h, -1))
        
        print("✗ No se encontró el punto de montaje")
        return self.trayectoria, intentos
    
    def trace_path(self, cell_details, dest):
        """Rastrea el camino desde el origen hasta el destino"""
        path = []
        row = dest[0]
        col = dest[1]
        
        # Rastrear el camino desde destino hasta origen usando celdas padre
        while not (cell_details[row][col].parent_i == row and 
                   cell_details[row][col].parent_j == col):
            path.append((row, col))
            temp_row = cell_details[row][col].parent_i
            temp_col = cell_details[row][col].parent_j
            row = temp_row
            col = temp_col
        
        # Agregar la celda origen
        path.append((row, col))
        # Invertir el camino para obtenerlo de origen a destino
        path.reverse()
        
        return path
    
    def busqueda_a_estrella(self):
        """
        Implementa el algoritmo A* para búsqueda heurística.
        Utiliza la distancia euclidiana y el relieve de la superficie 
        como función heurística.
        """
        print("\n=== BÚSQUEDA HEURÍSTICA (A*) ===")
        self.trayectoria = []
        
        src = self.pos_inicial
        dest = self.pos_objetivo
        
        # Verificar si el origen y destino son válidos
        if not self.is_valid(src[0], src[1]) or not self.is_valid(dest[0], dest[1]):
            print("Origen o destino es inválido")
            return self.trayectoria, 0
        
        # Verificar si ya estamos en el destino
        if self.is_destination(src[0], src[1]):
            print("Ya estamos en el destino")
            return self.trayectoria, 0
        
        # Inicializar la lista cerrada (celdas visitadas)
        closed_list = [[False for _ in range(self.size)] for _ in range(self.size)]
        
        # Inicializar los detalles de cada celda
        cell_details = [[Cell() for _ in range(self.size)] for _ in range(self.size)]
        
        # Inicializar los detalles de la celda de inicio
        i = src[0]
        j = src[1]
        cell_details[i][j].f = 0
        cell_details[i][j].g = 0
        cell_details[i][j].h = 0
        cell_details[i][j].parent_i = i
        cell_details[i][j].parent_j = j
        
        # Inicializar la lista abierta con la celda de inicio
        open_list = []
        heapq.heappush(open_list, (0.0, i, j))
        
        found_dest = False
        intentos = 0
        
        print(f"Iniciando desde posición B{self.pos_inicial}")
        print(f"Objetivo: encontrar posición A{self.pos_objetivo}")
        print(f"Usando heurística: distancia euclidiana + relieve de superficie")
        
        # Bucle principal del algoritmo A*
        while len(open_list) > 0:
            # Sacar la celda con el menor valor f de la lista abierta
            p = heapq.heappop(open_list)
            
            # Marcar la celda como visitada
            i = p[1]
            j = p[2]
            closed_list[i][j] = True
            intentos += 1
            
            valor_superficie = self.superficie[i][j]
            print(f"  Intento {intentos}: Explorando ({i}, {j}) - Relieve: {valor_superficie:.2f}, f={p[0]:.2f}")
            
            # Verificar solo 4 direcciones (horizontal y vertical, sin diagonales)
            # Esto corresponde al movimiento real del brazo robótico
            directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]  # Derecha, Izquierda, Abajo, Arriba
            
            for dir in directions:
                new_i = i + dir[0]
                new_j = j + dir[1]
                
                # Si el sucesor es válido y no visitado
                if (self.is_valid(new_i, new_j) and 
                    not closed_list[new_i][new_j]):
                    
                    # Si el sucesor es el destino
                    if self.is_destination(new_i, new_j):
                        # Establecer el padre de la celda destino
                        cell_details[new_i][new_j].parent_i = i
                        cell_details[new_i][new_j].parent_j = j
                        print(f"\n✓ PUNTO DE MONTAJE ENCONTRADO en ({new_i}, {new_j})")
                        
                        # Rastrear el camino desde origen a destino
                        self.trayectoria = self.trace_path(cell_details, dest)
                        
                        print(f"Intentos realizados: {intentos}")
                        print(f"Longitud del camino: {len(self.trayectoria)} pasos")
                        print(f"Camino encontrado: ", end="")
                        for idx, pos in enumerate(self.trayectoria):
                            if idx > 0:
                                print("->", end=" ")
                            print(f"{pos}", end=" ")
                        print()
                        
                        found_dest = True
                        return self.trayectoria, intentos
                    else:
                        # Calcular los nuevos valores f, g y h
                        # Solo movimientos ortogonales (horizontal/vertical)
                        g_new = cell_details[i][j].g + 1.0
                        
                        h_new = self.calculate_h_value(new_i, new_j)
                        f_new = g_new + h_new
                        
                        # Si la celda no está en la lista abierta o tiene mejor f
                        if (cell_details[new_i][new_j].f == float('inf') or 
                            cell_details[new_i][new_j].f > f_new):
                            # Agregar la celda a la lista abierta
                            heapq.heappush(open_list, (f_new, new_i, new_j))
                            # Actualizar los detalles de la celda
                            cell_details[new_i][new_j].f = f_new
                            cell_details[new_i][new_j].g = g_new
                            cell_details[new_i][new_j].h = h_new
                            cell_details[new_i][new_j].parent_i = i
                            cell_details[new_i][new_j].parent_j = j
        
        # Si no se encontró el destino
        if not found_dest:
            print("✗ No se pudo encontrar el punto de montaje")
        
        return self.trayectoria, intentos
    
    def visualizar_busqueda(self, trayectoria, titulo="Búsqueda"):
        """
        Visualiza la superficie y la trayectoria de búsqueda
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Mostrar superficie
        im = ax.imshow(self.superficie, cmap='YlOrRd', interpolation='nearest')
        plt.colorbar(im, ax=ax, label='Altura del relieve')
        
        # Marcar posición inicial B
        ax.plot(self.pos_inicial[1], self.pos_inicial[0], 'bs', 
                markersize=15, label='Posición inicial (B)', 
                markeredgecolor='blue', markeredgewidth=2)
        
        # Marcar posición objetivo A
        ax.plot(self.pos_objetivo[1], self.pos_objetivo[0], 'g*', 
                markersize=20, label='Punto de montaje (A)', 
                markeredgecolor='darkgreen', markeredgewidth=2)
        
        # Dibujar trayectoria
        if len(trayectoria) > 1:
            tray_array = np.array(trayectoria)
            ax.plot(tray_array[:, 1], tray_array[:, 0], 'c-', 
                    linewidth=2, alpha=0.6, label='Trayectoria')
            
            # Numerar puntos de la trayectoria
            for idx, (f, c) in enumerate(trayectoria):
                if idx % 2 == 0 or idx == len(trayectoria) - 1:  # Mostrar cada 2 puntos
                    ax.text(c, f, str(idx+1), color='white', 
                           ha='center', va='center', fontsize=8, fontweight='bold',
                           bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))
        
        ax.set_xlabel('Coordenada X (horizontal)')
        ax.set_ylabel('Coordenada Y (vertical)')
        ax.set_title(titulo)
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_xticks(range(self.size))
        ax.set_yticks(range(self.size))
        
        plt.tight_layout()
        plt.show()
    
    def visualizar_comparacion(self, tray_dfs, tray_astar, intentos_dfs, intentos_astar):
        """
        Visualiza ambas búsquedas lado a lado para comparación
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        # DFS
        im1 = ax1.imshow(self.superficie, cmap='YlOrRd', interpolation='nearest')
        ax1.plot(self.pos_inicial[1], self.pos_inicial[0], 'bs', 
                markersize=15, label='Posición inicial (B)', 
                markeredgecolor='blue', markeredgewidth=2)
        ax1.plot(self.pos_objetivo[1], self.pos_objetivo[0], 'g*', 
                markersize=20, label='Punto de montaje (A)', 
                markeredgecolor='darkgreen', markeredgewidth=2)
        
        if len(tray_dfs) > 1:
            tray_array = np.array(tray_dfs)
            ax1.plot(tray_array[:, 1], tray_array[:, 0], 'c-', 
                    linewidth=2, alpha=0.6, label='Trayectoria DFS')
        
        ax1.set_xlabel('Coordenada X')
        ax1.set_ylabel('Coordenada Y')
        ax1.set_title(f'Búsqueda en Profundidad (DFS)\n{intentos_dfs} intentos - {len(tray_dfs)} pasos')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        plt.colorbar(im1, ax=ax1, label='Altura')
        
        # A*
        im2 = ax2.imshow(self.superficie, cmap='YlOrRd', interpolation='nearest')
        ax2.plot(self.pos_inicial[1], self.pos_inicial[0], 'bs', 
                markersize=15, label='Posición inicial (B)', 
                markeredgecolor='blue', markeredgewidth=2)
        ax2.plot(self.pos_objetivo[1], self.pos_objetivo[0], 'g*', 
                markersize=20, label='Punto de montaje (A)', 
                markeredgecolor='darkgreen', markeredgewidth=2)
        
        if len(tray_astar) > 1:
            tray_array = np.array(tray_astar)
            ax2.plot(tray_array[:, 1], tray_array[:, 0], 'm-', 
                    linewidth=2, alpha=0.6, label='Trayectoria A*')
        
        ax2.set_xlabel('Coordenada X')
        ax2.set_ylabel('Coordenada Y')
        ax2.set_title(f'Búsqueda Heurística (A*)\n{intentos_astar} intentos - {len(tray_astar)} pasos')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        plt.colorbar(im2, ax=ax2, label='Altura')
        
        plt.tight_layout()
        plt.show()


# ==================== EJECUCIÓN DEL PROGRAMA ====================

if __name__ == "__main__":
    # Crear instancia de búsqueda
    busqueda = BusquedaMotor(size=10)
    
    # Definir posiciones
    pos_inicial_B = (0, 0)  # Posición teórica inicial
    pos_objetivo_A = (7, 8)  # Posición real del punto de montaje
    
    # Generar superficie con el anillo prominente
    superficie = busqueda.generar_superficie(pos_inicial_B, pos_objetivo_A)
    
    print("=" * 70)
    print("SIMULACIÓN DE BÚSQUEDA DEL PUNTO DE MONTAJE EN EL MOTOR")
    print("=" * 70)
    print(f"Posición inicial B (teórica): {pos_inicial_B}")
    print(f"Posición objetivo A (real): {pos_objetivo_A}")
    print(f"Desplazamiento real: ΔX={pos_objetivo_A[1] - pos_inicial_B[1]}, ΔY={pos_objetivo_A[0] - pos_inicial_B[0]}")
    print("=" * 70)
    
    # Realizar búsqueda en profundidad
    trayectoria_dfs, intentos_dfs = busqueda.busqueda_profundidad()
    
    # Realizar búsqueda A*
    trayectoria_astar, intentos_astar = busqueda.busqueda_a_estrella()
    
    # Visualización comparativa
    busqueda.visualizar_comparacion(trayectoria_dfs, trayectoria_astar, 
                                     intentos_dfs, intentos_astar)
    
    # Comparación de resultados
    print("\n" + "=" * 70)
    print("COMPARACIÓN DE MÉTODOS")
    print("=" * 70)
    print(f"Búsqueda en Profundidad (DFS):")
    print(f"  - Intentos (nodos explorados): {intentos_dfs}")
    print(f"  - Longitud del camino: {len(trayectoria_dfs)} pasos")
    print()
    print(f"Búsqueda Heurística (A*):")
    print(f"  - Intentos (nodos explorados): {intentos_astar}")
    print(f"  - Longitud del camino: {len(trayectoria_astar)} pasos")
    print()
    
    if intentos_astar < intentos_dfs:
        mejora_intentos = ((intentos_dfs - intentos_astar) / intentos_dfs * 100)
        print(f"✓ A* exploró {intentos_dfs - intentos_astar} nodos MENOS que DFS")
        print(f"  Mejora en eficiencia: {mejora_intentos:.1f}%")
        print()
        print("VENTAJAS DE A*:")
        print("  • Utiliza función heurística (distancia + relieve)")
        print("  • Explora primero los nodos más prometedores")
        print("  • Garantiza el camino más corto (si la heurística es admisible)")
        print("  • Mucho más eficiente en espacios de búsqueda grandes")
    else:
        print(f"⚠ En este caso particular, DFS fue más eficiente")
        print(f"  (Esto puede ocurrir si el objetivo está muy cerca del inicio)")
    
    print("\n" + "=" * 70)
    print("CONCLUSIÓN:")
    print("Para el problema del robot de montaje, A* es superior porque:")
    print("• Reduce significativamente el número de 'palpados' necesarios")
    print("• Utiliza información del entorno (relieve) para guiar la búsqueda")
    print("• Minimiza el tiempo de parada de la línea de producción")
    print("=" * 70)
