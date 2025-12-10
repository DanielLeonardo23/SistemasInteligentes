"""
Script para iniciar la aplicación Streamlit con mensajes informativos.
"""

import sys
import subprocess
import webbrowser
import time
import os

print("=" * 60)
print("INICIANDO SISTEMA DE LÓGICA DIFUSA")
print("=" * 60)
print("\nVerificando archivos necesarios...")

# Verificar archivos
archivos_necesarios = ['app.py', 'bd_students_per_v2.csv', 
                       'fuzzy_system.py', 'membership_functions.py', 
                       'fcm_clustering.py']

todos_ok = True
for archivo in archivos_necesarios:
    if os.path.exists(archivo):
        print(f"  ✅ {archivo}")
    else:
        print(f"  ❌ {archivo} - NO ENCONTRADO")
        todos_ok = False

if not todos_ok:
    print("\n❌ Faltan archivos necesarios. Por favor, verifica que todos los archivos estén en el directorio.")
    sys.exit(1)

print("\n✅ Todos los archivos están presentes.")
print("\nIniciando servidor Streamlit...")
print("=" * 60)
print("\nLa aplicación se abrirá automáticamente en tu navegador.")
print("Si no se abre, ve manualmente a: http://localhost:8501")
print("\nPara detener el servidor, presiona Ctrl+C")
print("=" * 60)
print()

# Intentar abrir el navegador después de un breve delay
def abrir_navegador():
    time.sleep(3)  # Esperar 3 segundos para que el servidor inicie
    try:
        webbrowser.open('http://localhost:8501')
        print("\n✅ Navegador abierto automáticamente")
    except:
        print("\n⚠️  No se pudo abrir el navegador automáticamente")
        print("   Por favor, abre manualmente: http://localhost:8501")

import threading
thread = threading.Thread(target=abrir_navegador)
thread.daemon = True
thread.start()

# Ejecutar streamlit
try:
    subprocess.run([sys.executable, '-m', 'streamlit', 'run', 'app.py'], check=True)
except KeyboardInterrupt:
    print("\n\nServidor detenido por el usuario.")
except Exception as e:
    print(f"\n❌ Error al ejecutar Streamlit: {e}")
    sys.exit(1)

