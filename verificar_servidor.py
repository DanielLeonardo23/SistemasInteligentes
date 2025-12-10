"""
Script para verificar que el servidor Streamlit esté funcionando.
"""

import time
import socket
import subprocess
import sys
import webbrowser

def verificar_puerto(host, port, timeout=1):
    """Verifica si un puerto está abierto."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        result = sock.connect_ex((host, port))
        sock.close()
        return result == 0
    except:
        return False

print("🔍 Verificando servidor Streamlit...")
print("=" * 60)

# Verificar si el puerto está abierto
if verificar_puerto('localhost', 8501):
    print("✅ El servidor ya está ejecutándose en el puerto 8501")
    print("\n🌐 Abriendo navegador...")
    webbrowser.open('http://localhost:8501')
else:
    print("❌ El servidor NO está ejecutándose")
    print("\n🚀 Iniciando servidor Streamlit...")
    print("   Esto puede tomar unos segundos...")
    print("=" * 60)
    
    # Iniciar servidor
    try:
        process = subprocess.Popen(
            [sys.executable, '-m', 'streamlit', 'run', 'app.py', '--server.headless', 'true'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        # Esperar a que el servidor inicie
        max_intentos = 30
        for i in range(max_intentos):
            time.sleep(1)
            if verificar_puerto('localhost', 8501):
                print(f"\n✅ Servidor iniciado exitosamente después de {i+1} segundos")
                print("\n🌐 Abriendo navegador...")
                webbrowser.open('http://localhost:8501')
                print("\n" + "=" * 60)
                print("✅ La aplicación está lista!")
                print("   URL: http://localhost:8501")
                print("\n⚠️  Para detener el servidor, presiona Ctrl+C en la terminal")
                print("=" * 60)
                break
            print(f"   Esperando... ({i+1}/{max_intentos})", end='\r')
        else:
            print("\n❌ El servidor no inició en el tiempo esperado")
            print("   Verifica que no haya errores en el código")
            process.terminate()
            
    except Exception as e:
        print(f"\n❌ Error al iniciar el servidor: {e}")

