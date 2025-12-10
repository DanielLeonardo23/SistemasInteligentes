# 🐳 Guía de Despliegue con Docker

## 🚀 Despliegue Rápido (3 comandos)

### Opción 1: Docker Compose (Recomendado)
```bash
# 1. Construir imagen
docker-compose build

# 2. Iniciar aplicación
docker-compose up -d

# 3. Abrir en navegador
# http://localhost:8501
```

### Opción 2: Docker directo
```bash
# 1. Construir imagen
docker build -t fuzzy-logic-app .

# 2. Ejecutar contenedor
docker run -d -p 8501:8501 --name fuzzy-app fuzzy-logic-app

# 3. Abrir en navegador
# http://localhost:8501
```

---

## 📋 Comandos Útiles

### Ver logs
```bash
docker-compose logs -f
# o
docker logs -f fuzzy-app
```

### Detener aplicación
```bash
docker-compose down
# o
docker stop fuzzy-app
```

### Reiniciar
```bash
docker-compose restart
# o
docker restart fuzzy-app
```

### Eliminar todo
```bash
docker-compose down -v
docker rmi fuzzy-logic-app
```

---

## 🔧 Configuración Avanzada

### Cambiar puerto
Edita `docker-compose.yml`:
```yaml
ports:
  - "8080:8501"  # Ahora en puerto 8080
```

### Montar datos personalizados
```yaml
volumes:
  - ./mi_dataset.csv:/app/student_data.csv:ro
```

---

## 📦 Archivos Creados

- ✅ `Dockerfile` - Imagen optimizada
- ✅ `docker-compose.yml` - Orquestación
- ✅ `.dockerignore` - Optimización de build
- ✅ `DEPLOY.md` - Esta guía

---

## ⚡ Optimizaciones Incluidas

1. **Imagen ligera** - Python 3.9-slim (~150MB)
2. **Cache de layers** - Requirements primero
3. **Sin archivos innecesarios** - .dockerignore
4. **Healthcheck** - Monitoreo automático
5. **Headless mode** - Sin overhead de UI

---

## 🌐 Despliegue en Producción

### Railway
```bash
railway login
railway init
railway up
```

### Heroku
```bash
heroku create mi-fuzzy-app
heroku container:push web
heroku container:release web
```

### AWS/GCP/Azure
Usa el `Dockerfile` incluido con sus servicios de contenedores.
