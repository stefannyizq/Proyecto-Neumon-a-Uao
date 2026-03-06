# 🩺 Sistema Inteligente de Apoyo al Diagnóstico de Neumonía

**Estudiante:** Stefanny Izquierdo Ramos  
**Universidad Autónoma de Occidente – UAO**  
**Curso:** Desarrollo de Proyectos de Inteligencia Artificial  
**Entrega Final**

---

## 1️⃣ Descripción General

Este proyecto implementa un sistema de apoyo al diagnóstico médico basado en Deep Learning para la detección automática de neumonía en imágenes radiográficas de tórax.

El sistema clasifica las imágenes en tres categorías:

- 🦠 Neumonía Bacteriana
- 🦠 Neumonía Viral
- ✅ Normal

Además, incorpora una visualización explicativa mediante **Grad-CAM**, permitiendo identificar las regiones de la imagen que influyeron en la decisión del modelo.

---

## 2️⃣ Objetivos del Proyecto

- Implementar un modelo de clasificación de imágenes médicas.
- Construir una interfaz gráfica funcional.
- Aplicar principios de diseño de software (modularización y cohesión).
- Implementar pruebas unitarias con pytest.
- Gestionar el proyecto con Git.
- Desplegar el sistema mediante Docker.

---

## 3️⃣ Arquitectura del Sistema

El proyecto fue diseñado bajo principios de **bajo acoplamiento y alta cohesión**, separando responsabilidades:

### 🔹 detector_neumonia.py
- Controla la interfaz gráfica (Tkinter)
- Ejecuta predicción
- Genera heatmap con Grad-CAM
- Orquesta el flujo del sistema

### 🔹 image_utils.py
- Lectura de imágenes JPG
- Lectura de imágenes DICOM
- Preprocesamiento
- Normalización
- Redimensionamiento
- Preparación de batch

Esta separación evita dependencias circulares y mejora mantenibilidad.

---

## 4️⃣ Flujo del Sistema

1. El usuario carga una imagen (JPG o DICOM)
2. Se realiza preprocesamiento:
   - Resize a 512x512
   - Conversión a escala de grises
   - CLAHE para mejora de contraste
   - Normalización
   - Expansión de dimensiones
3. El modelo realiza la predicción
4. Se calcula la probabilidad
5. Se genera el mapa de activación (Grad-CAM)
6. Se muestran resultados en interfaz

---

## 5️⃣ Explicabilidad: Grad-CAM

Se implementó Grad-CAM utilizando `tf.GradientTape` para:

- Calcular gradientes respecto a la última capa convolucional
- Promediar gradientes
- Generar mapa de activación
- Superponer heatmap sobre la imagen original

Esto permite interpretar el comportamiento del modelo.

---

## 6️⃣ Pruebas Unitarias

Se implementaron dos pruebas usando **pytest**:

### ✔ test_preprocess_shape
Valida que el preprocesamiento retorne una imagen con forma:

### ✔ test_read_jpg_file
Valida:
- Forma correcta (512x512x3)
- Tipo de dato uint8

### Ejecutar pruebas

```bash
pytest

