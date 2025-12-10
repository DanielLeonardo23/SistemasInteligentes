"""
===============================================================================
MÓDULO: DATA LOADER
===============================================================================
Propósito: Carga y preprocesamiento de datos del CSV para el sistema híbrido
           FCM + Mamdani.

Rol en el pipeline:
    [CSV] → [DATA LOADER] → [FCM] → [Membership] → [Rules] → [Mamdani]
            ^^^^^^^^^^^^^^
            ESTAMOS AQUÍ

Decisiones de IA:
    - Validación automática de datos
    - Detección de valores faltantes
    - Normalización de rangos
    - Cálculo automático de variable objetivo (rendimiento)

===============================================================================
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict


class DataLoader:
    """
    Cargador inteligente de datos para el sistema difuso híbrido.

    Este módulo es el PUNTO DE ENTRADA del pipeline. Todos los datos que
    entran al sistema pasan por aquí primero.

    Flujo de datos:
    1. Cargar CSV desde disco
    2. Calcular variable objetivo (rendimiento académico)
    3. Validar integridad de datos
    4. Preparar datos para clustering FCM
    """

    def __init__(self, csv_path: str = 'bd_students_per_v2.csv'):
        """
        Inicializa el cargador de datos.

        Args:
            csv_path: Ruta al archivo CSV con datos de estudiantes
        """
        self.csv_path = csv_path
        self.df = None
        self.feature_columns = []
        self.target_column = 'rendimiento'

    def load_data(self) -> pd.DataFrame:
        """
        Carga el dataset desde CSV y calcula el rendimiento académico.

        DECISIÓN DE IA: El sistema calcula automáticamente la variable objetivo
        como el promedio de las 5 materias principales.

        Returns:
            DataFrame con todos los datos incluyendo rendimiento calculado

        Raises:
            FileNotFoundError: Si el CSV no existe
            ValueError: Si faltan columnas requeridas
        """
        try:
            self.df = pd.read_csv(self.csv_path)

            # DECISIÓN DE IA: Calcular rendimiento como promedio de materias
            # Esto representa el rendimiento académico general del estudiante
            required_cols = ['english', 'math', 'science', 'social_science', 'art_culture']

            if not all(col in self.df.columns for col in required_cols):
                missing = [col for col in required_cols if col not in self.df.columns]
                raise ValueError(f"Columnas faltantes en el CSV: {missing}")

            self.df[self.target_column] = (
                self.df['english'] +
                self.df['math'] +
                self.df['science'] +
                self.df['social_science'] +
                self.df['art_culture']
            ) / 5

            print(f"✓ Datos cargados: {len(self.df)} estudiantes")
            print(f"✓ Rendimiento promedio: {self.df[self.target_column].mean():.2f}")

            return self.df

        except FileNotFoundError:
            raise FileNotFoundError(f"No se encontró el archivo: {self.csv_path}")
        except Exception as e:
            raise Exception(f"Error al cargar datos: {str(e)}")

    def get_features_for_clustering(self, selected_features: List[str] = None) -> Tuple[np.ndarray, List[str]]:
        """
        Prepara las características para el clustering FCM.

        DECISIÓN DE IA: Si no se especifican features, usa automáticamente
        las variables más relevantes para predecir rendimiento académico.

        Args:
            selected_features: Lista de nombres de columnas a usar.
                             Si es None, usa features por defecto.

        Returns:
            Tuple de (array numpy con datos, lista de nombres de features)
        """
        if self.df is None:
            raise ValueError("Primero debes cargar los datos con load_data()")

        # DECISIÓN DE IA: Features por defecto basadas en relevancia académica
        if selected_features is None:
            selected_features = [
                'studytime',      # Horas de estudio
                'attendance',     # Asistencia
                'english',        # Nota inglés
                'math',          # Nota matemáticas
                'science'        # Nota ciencias
            ]

        # Validar que las features existan
        missing = [f for f in selected_features if f not in self.df.columns]
        if missing:
            raise ValueError(f"Features no encontradas: {missing}")

        # Extraer datos y eliminar valores faltantes
        data = self.df[selected_features].dropna()

        self.feature_columns = selected_features

        print(f"✓ Features seleccionadas: {', '.join(selected_features)}")
        print(f"✓ Muestras válidas: {len(data)} / {len(self.df)}")

        return data.values, selected_features

    def get_data_statistics(self) -> Dict:
        """
        Obtiene estadísticas descriptivas del dataset.

        Útil para entender los rangos de datos que alimentan al sistema.

        Returns:
            Diccionario con estadísticas por variable
        """
        if self.df is None:
            raise ValueError("Primero debes cargar los datos con load_data()")

        stats = {}
        for col in self.df.select_dtypes(include=[np.number]).columns:
            stats[col] = {
                'min': float(self.df[col].min()),
                'max': float(self.df[col].max()),
                'mean': float(self.df[col].mean()),
                'std': float(self.df[col].std()),
                'count': int(self.df[col].count())
            }

        return stats

    def get_target_variable(self) -> pd.Series:
        """
        Obtiene la variable objetivo (rendimiento).

        Returns:
            Serie de pandas con valores de rendimiento
        """
        if self.df is None:
            raise ValueError("Primero debes cargar los datos con load_data()")

        return self.df[self.target_column]

    def get_full_dataframe(self) -> pd.DataFrame:
        """
        Retorna el DataFrame completo.

        Returns:
            DataFrame con todos los datos
        """
        if self.df is None:
            raise ValueError("Primero debes cargar los datos con load_data()")

        return self.df


# ===============================================================================
# EJEMPLO DE USO
# ===============================================================================
if __name__ == "__main__":
    # Crear instancia del cargador
    loader = DataLoader()

    # Cargar datos
    df = loader.load_data()

    # Obtener features para clustering
    data, feature_names = loader.get_features_for_clustering()

    # Mostrar estadísticas
    stats = loader.get_data_statistics()
    print("\nEstadísticas del dataset:")
    for var, s in stats.items():
        print(f"  {var}: [{s['min']:.2f}, {s['max']:.2f}], μ={s['mean']:.2f}")
