"""
Sistema de lógica difusa tipo Mamdani.
Incluye motor de inferencia y desfuzzificación.
"""

import numpy as np
from membership_functions import MembershipFunction, TriangularMF, TrapezoidalMF


class FuzzyVariable:
    """Variable difusa con sus funciones de pertenencia."""
    
    def __init__(self, name, min_val, max_val, membership_functions=None):
        self.name = name
        self.min_val = min_val
        self.max_val = max_val
        self.membership_functions = membership_functions or {}
    
    def fuzzify(self, value):
        """
        Fuzzifica un valor crisp, retornando el grado de pertenencia
        a cada conjunto difuso.
        
        Returns:
            dict: {nombre_conjunto: grado_pertenencia}
        """
        result = {}
        for mf_name, mf in self.membership_functions.items():
            result[mf_name] = float(mf.evaluate(value))
        return result
    
    def add_membership_function(self, name, mf):
        """Añade una función de pertenencia."""
        self.membership_functions[name] = mf
    
    def remove_membership_function(self, name):
        """Elimina una función de pertenencia."""
        if name in self.membership_functions:
            del self.membership_functions[name]


class FuzzyRule:
    """Regla difusa IF-THEN."""
    
    def __init__(self, antecedents, consequent, weight=1.0):
        """
        Args:
            antecedents: dict {variable_name: conjunto_difuso}
            consequent: tuple (variable_name, conjunto_difuso)
            weight: peso de la regla (0-1)
        """
        self.antecedents = antecedents  # {'studytime': 'Alto', 'attendance': 'Bajo', ...}
        self.consequent = consequent  # ('rendimiento', 'Medio')
        self.weight = weight
    
    def evaluate_antecedents(self, fuzzified_inputs):
        """
        Evalúa los antecedentes de la regla dados los valores fuzzificados.
        
        Args:
            fuzzified_inputs: dict {variable_name: {conjunto: grado}}
        
        Returns:
            float: grado de activación de la regla (mínimo de los antecedentes)
        """
        activation_degrees = []
        
        for var_name, fuzzy_set in self.antecedents.items():
            if var_name in fuzzified_inputs:
                degree = fuzzified_inputs[var_name].get(fuzzy_set, 0.0)
                activation_degrees.append(degree)
        
        if not activation_degrees:
            return 0.0
        
        # Operador AND (mínimo)
        return min(activation_degrees) * self.weight
    
    def __str__(self):
        """Representación de la regla."""
        antecedents_str = " AND ".join([f"{var}={set_name}" 
                                       for var, set_name in self.antecedents.items()])
        consequent_str = f"{self.consequent[0]}={self.consequent[1]}"
        return f"IF {antecedents_str} THEN {consequent_str} (weight={self.weight})"


class MamdaniFuzzySystem:
    """Sistema de inferencia difusa tipo Mamdani."""
    
    def __init__(self):
        self.input_variables = {}
        self.output_variables = {}
        self.rules = []
    
    def add_input_variable(self, variable):
        """Añade una variable de entrada."""
        self.input_variables[variable.name] = variable
    
    def add_output_variable(self, variable):
        """Añade una variable de salida."""
        self.output_variables[variable.name] = variable
    
    def add_rule(self, rule):
        """Añade una regla al sistema."""
        self.rules.append(rule)
    
    def remove_rule(self, index):
        """Elimina una regla por índice."""
        if 0 <= index < len(self.rules):
            self.rules.pop(index)
    
    def infer(self, crisp_inputs, output_var_name):
        """
        Realiza inferencia difusa.
        
        Args:
            crisp_inputs: dict {variable_name: valor_crisp}
            output_var_name: nombre de la variable de salida
        
        Returns:
            dict con la función de pertenencia resultante y el valor crisp desfuzzificado
        """
        # 1. Fuzzificación
        fuzzified_inputs = {}
        for var_name, value in crisp_inputs.items():
            if var_name in self.input_variables:
                fuzzified_inputs[var_name] = self.input_variables[var_name].fuzzify(value)
        
        # 2. Evaluación de reglas
        output_var = self.output_variables[output_var_name]
        aggregated_output = np.zeros(1000)  # Discretización para desfuzzificación
        x_range = np.linspace(output_var.min_val, output_var.max_val, 1000)
        
        for rule in self.rules:
            if rule.consequent[0] != output_var_name:
                continue
            
            # Grado de activación
            activation = rule.evaluate_antecedents(fuzzified_inputs)
            
            if activation > 0:
                # Obtener función de pertenencia del consecuente
                consequent_set = rule.consequent[1]
                if consequent_set in output_var.membership_functions:
                    mf = output_var.membership_functions[consequent_set]
                    membership_values = mf.evaluate(x_range)
                    
                    # Aplicar operador de implicación (mínimo) y agregación (máximo)
                    clipped = np.minimum(membership_values, activation)
                    aggregated_output = np.maximum(aggregated_output, clipped)
        
        # 3. Desfuzzificación (centroide)
        crisp_output = self._defuzzify_centroid(x_range, aggregated_output)
        
        return {
            'fuzzy_output': aggregated_output,
            'x_range': x_range,
            'crisp_output': crisp_output
        }
    
    def _defuzzify_centroid(self, x_range, membership_values):
        """
        Desfuzzificación por método del centroide.
        
        Args:
            x_range: array con los valores del dominio
            membership_values: array con los grados de pertenencia
        
        Returns:
            float: valor crisp desfuzzificado
        """
        # Evitar división por cero
        if np.sum(membership_values) == 0:
            return (x_range[0] + x_range[-1]) / 2
        
        numerator = np.sum(x_range * membership_values)
        denominator = np.sum(membership_values)
        
        return numerator / denominator if denominator > 0 else (x_range[0] + x_range[-1]) / 2
    
    def get_rules_summary(self):
        """Retorna un resumen de las reglas."""
        return [str(rule) for rule in self.rules]

