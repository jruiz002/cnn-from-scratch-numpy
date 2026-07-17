# CNN desde cero con NumPy — Forward y Backward Pass

Laboratorio de la Semana 2 del curso de **Deep Learning**. Implementa el pipeline
completo de una red neuronal convolucional (forward y backward) sobre una imagen
real del dataset de dígitos de scikit-learn, usando **únicamente NumPy**. Sin
PyTorch, TensorFlow ni funciones de convolución/backprop de librerías externas.

## Arquitectura

```
Imagen 8x8  ->  Conv(3x3) + bias  ->  ReLU  ->  MaxPool(2x2)  ->  Flatten  ->  Dense(9->1) + sigmoid  ->  BCE Loss
```

Tarea: clasificación binaria — predecir si la imagen es el dígito `0` (`y = 0`).
Los pesos iniciales (kernel diagonal 3x3, `bias_conv = -1`, capa densa con
`seed=0`) son fijos: el autograder depende de esos valores exactos.

## Pipeline por bloques

| Bloque | Componente | Pts | Dirección |
|--------|-----------|:---:|-----------|
| 0  | Datos y pesos iniciales (dado) | — | — |
| 1  | Convolución 2D (stride 1, sin padding) → 6x6 | 5 | forward |
| 2  | ReLU elemento a elemento | 4 | forward |
| 3  | Max Pooling 2x2 + índices del máximo → 3x3 | 5 | forward |
| 4  | Flatten + capa densa + sigmoid | 5 | forward |
| 5  | Pérdida BCE | 4 | forward |
| 6  | Gradientes de la capa densa | 6 | backward |
| 7  | Backward flatten + max pooling | 5 | backward |
| 8  | Backward ReLU | 4 | backward |
| 9  | Gradiente del kernel + bias conv | 5 | backward |
| 10 | Actualización de pesos + convergencia | 2 | update |
| 11 | Visualización del pipeline | — | — |
| 12 | Preguntas de análisis | 30* | — |
| 13 | Nota automática | — | — |

\* Sección de código: **45 pts** (autograder). Preguntas: 30 pts, comentarios: 25 pts (manual).

## Detalles clave de implementación

- **Max pooling** guarda `pool_idx` (3,3,2) con las coordenadas *globales* del
  máximo de cada ventana. El backward las usa para enrutar el gradiente solo al
  píxel ganador; el resto recibe cero.
- **Backward ReLU** aplica la máscara `feature_map_pre > 0` sobre el gradiente
  entrante.
- **Gradiente del kernel** acumula `dL_dfmp[i,j] * region` sobre las 36
  posiciones del feature map; el bias conv acumula la suma de `dL_dfmp`.
- **Convergencia**: tras un paso de gradiente descendente (`alpha = 0.01`) se
  re-ejecuta el forward pass y se verifica que `loss_new < loss`.

## Requisitos

```
numpy
matplotlib
scikit-learn   # solo load_digits, para el dato de entrada
```

```bash
pip install numpy matplotlib scikit-learn
```

## Ejecución

Abrir el notebook y ejecutar las celdas **en orden** (dependen del estado previo):

```bash
jupyter notebook Lab_Semana2_CNN_v2_Estudiante.ipynb
```

El Bloque 13 imprime la nota automática de la sección de código (`__/45`). Con
todos los bloques correctos: `45/45`.

## Entrega

Notebook ejecutado (`.ipynb`) con todas las celdas con salida visible.
