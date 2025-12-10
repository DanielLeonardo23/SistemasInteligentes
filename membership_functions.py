"""
Módulo de funciones de pertenencia para lógica difusa.
Incluye funciones triangulares y trapezoidales.
"""

import numpy as np
import matplotlib.pyplot as plt


class MembershipFunction:
    """Clase base para funciones de pertenencia."""
    
    def __init__(self, name, params):
        self.name = name
        self.params = params
    
    def evaluate(self, x):
        """Evalúa el grado de pertenencia para un valor x."""
        raise NotImplementedError
    
    def plot(self, x_range, ax=None, label=None):
        """Grafica la función de pertenencia."""
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 4))
        
        x = np.linspace(x_range[0], x_range[1], 1000)
        y = self.evaluate(x)
        
        ax.plot(x, y, label=label or self.name, linewidth=2)
        ax.set_xlabel('Valor')
        ax.set_ylabel('Grado de Pertenencia')
        ax.set_title(f'Función de Pertenencia: {self.name}')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.1])
        ax.legend()
        
        return ax


class TriangularMF(MembershipFunction):
    """Función de pertenencia triangular."""
    
    def __init__(self, name, a, b, c):
        """
        Parámetros:
        - a: punto izquierdo (donde la función empieza a subir)
        - b: punto central (donde alcanza el máximo = 1)
        - c: punto derecho (donde la función baja a 0)
        """
        super().__init__(name, {'a': a, 'b': b, 'c': c})
        self.a = a
        self.b = b
        self.c = c
    
    def evaluate(self, x):
        """Evalúa la función triangular."""
        x = np.asarray(x)
        result = np.zeros_like(x, dtype=float)
        
        # Zona izquierda (a <= x < b)
        mask1 = (x >= self.a) & (x < self.b)
        if self.b != self.a:
            result[mask1] = (x[mask1] - self.a) / (self.b - self.a)
        
        # Punto máximo (x == b)
        mask2 = (x == self.b)
        result[mask2] = 1.0
        
        # Zona derecha (b < x <= c)
        mask3 = (x > self.b) & (x <= self.c)
        if self.c != self.b:
            result[mask3] = (self.c - x[mask3]) / (self.c - self.b)
        
        return result


class TrapezoidalMF(MembershipFunction):
    """Función de pertenencia trapezoidal."""
    
    def __init__(self, name, a, b, c, d):
        """
        Parámetros:
        - a: punto izquierdo (donde la función empieza a subir)
        - b: inicio de la meseta (donde alcanza 1)
        - c: fin de la meseta (donde empieza a bajar)
        - d: punto derecho (donde llega a 0)
        """
        super().__init__(name, {'a': a, 'b': b, 'c': c, 'd': d})
        self.a = a
        self.b = b
        self.c = c
        self.d = d
    
    def evaluate(self, x):
        """Evalúa la función trapezoidal."""
        x = np.asarray(x)
        result = np.zeros_like(x, dtype=float)
        
        # Zona izquierda (a <= x < b)
        mask1 = (x >= self.a) & (x < self.b)
        if self.b != self.a:
            result[mask1] = (x[mask1] - self.a) / (self.b - self.a)
        
        # Meseta (b <= x <= c)
        mask2 = (x >= self.b) & (x <= self.c)
        result[mask2] = 1.0
        
        # Zona derecha (c < x <= d)
        mask3 = (x > self.c) & (x <= self.d)
        if self.d != self.c:
            result[mask3] = (self.d - x[mask3]) / (self.d - self.c)
        
        return result


def create_default_membership_functions(variable_name, min_val, max_val, num_sets=3, use_trapezoidal=False):
    """
    Crea funciones de pertenencia por defecto para una variable.
    
    Args:
        variable_name: nombre de la variable
        min_val: valor mínimo del rango
        max_val: valor máximo del rango
        num_sets: número de conjuntos difusos (3: Bajo, Medio, Alto)
        use_trapezoidal: si True, usa funciones trapezoidales para los extremos
    
    Returns:
        dict con las funciones de pertenencia
    """
    mfs = {}
    range_size = max_val - min_val
    
    if num_sets == 3:
        # Bajo, Medio, Alto
        step = range_size / 4
        
        if use_trapezoidal:
            # Bajo: trapezoidal (meseta en valores muy bajos)
            mfs['Bajo'] = TrapezoidalMF(
                f'{variable_name}_Bajo',
                min_val,
                min_val,
                min_val + step,
                min_val + 2*step
            )
            
            # Medio: triangular
            mfs['Medio'] = TriangularMF(
                f'{variable_name}_Medio',
                min_val + step,
                min_val + 2*step,
                min_val + 3*step
            )
            
            # Alto: trapezoidal (meseta en valores muy altos)
            mfs['Alto'] = TrapezoidalMF(
                f'{variable_name}_Alto',
                min_val + 2*step,
                min_val + 3*step,
                max_val,
                max_val
            )
        else:
            # Todas triangulares
            mfs['Bajo'] = TriangularMF(
                f'{variable_name}_Bajo',
                min_val,
                min_val + step,
                min_val + 2*step
            )
            
            mfs['Medio'] = TriangularMF(
                f'{variable_name}_Medio',
                min_val + step,
                min_val + 2*step,
                min_val + 3*step
            )
            
            mfs['Alto'] = TriangularMF(
                f'{variable_name}_Alto',
                min_val + 2*step,
                min_val + 3*step,
                max_val
            )
    
    elif num_sets == 5:
        # Muy Bajo, Bajo, Medio, Alto, Muy Alto
        step = range_size / 6
        
        if use_trapezoidal:
            # Muy Bajo: trapezoidal (meseta en valores extremadamente bajos)
            mfs['Muy_Bajo'] = TrapezoidalMF(
                f'{variable_name}_Muy_Bajo',
                min_val,
                min_val,
                min_val + step,
                min_val + 2*step
            )
            
            # Bajo: triangular
            mfs['Bajo'] = TriangularMF(
                f'{variable_name}_Bajo',
                min_val + step,
                min_val + 2*step,
                min_val + 3*step
            )
            
            # Medio: triangular
            mfs['Medio'] = TriangularMF(
                f'{variable_name}_Medio',
                min_val + 2*step,
                min_val + 3*step,
                min_val + 4*step
            )
            
            # Alto: triangular
            mfs['Alto'] = TriangularMF(
                f'{variable_name}_Alto',
                min_val + 3*step,
                min_val + 4*step,
                min_val + 5*step
            )
            
            # Muy Alto: trapezoidal (meseta en valores extremadamente altos)
            mfs['Muy_Alto'] = TrapezoidalMF(
                f'{variable_name}_Muy_Alto',
                min_val + 4*step,
                min_val + 5*step,
                max_val,
                max_val
            )
        else:
            # Todas triangulares
            mfs['Muy_Bajo'] = TriangularMF(
                f'{variable_name}_Muy_Bajo',
                min_val,
                min_val + step,
                min_val + 2*step
            )
            
            mfs['Bajo'] = TriangularMF(
                f'{variable_name}_Bajo',
                min_val + step,
                min_val + 2*step,
                min_val + 3*step
            )
            
            mfs['Medio'] = TriangularMF(
                f'{variable_name}_Medio',
                min_val + 2*step,
                min_val + 3*step,
                min_val + 4*step
            )
            
            mfs['Alto'] = TriangularMF(
                f'{variable_name}_Alto',
                min_val + 3*step,
                min_val + 4*step,
                min_val + 5*step
            )
            
            mfs['Muy_Alto'] = TriangularMF(
                f'{variable_name}_Muy_Alto',
                min_val + 4*step,
                min_val + 5*step,
                max_val
            )
    
    return mfs

