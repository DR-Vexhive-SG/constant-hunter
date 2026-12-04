# Salida de la demo

Transcripción real de la demo, en Fedora 44 con CUDA 13.1 y una NVIDIA GTX 1650 (`sm_75`). Se reproduce con:

```sh
make -C src/scripts           # nvcc -O2 -arch=sm_75 -o constant_hunter_demo ../cuda/constant_hunter_demo.cu
make -C src/scripts example
```

## Ejemplo: una coincidencia real

`14159265` son las primeras cifras decimales de π, así que buscarla en `datasets/samples/pi_sample.txt`
devuelve una coincidencia en la posición 1.

```
Datos de prueba (51 bytes)
Patrones: 1 secuencia personalizada

Ejecutando búsqueda demo...

[1/1] custom: Patrón personalizado
   Coincidencias: 1 | Tiempo: 0.21 ms
   Primeras posiciones: 1
```

## Ejecución por defecto: las tres constantes

Sin argumentos, la demo usa sus propios 92 dígitos de π y las tres constantes del binario. En 92 dígitos no
aparece ninguna de las tres secuencias, así que el resultado es cero coincidencias; eso no mide rendimiento
(la entrada no llega a 1 GB), solo muestra el camino completo: copia a GPU, kernel y recogida de posiciones.

```
Datos de prueba (92 bytes) [dígitos internos de pi]
Patrones: 3 constantes físicas

Ejecutando búsqueda demo...

[1/3] c: Velocidad de la luz
   Coincidencias: 0 | Tiempo: 0.18 ms

[2/3] h: Constante de Planck
   Coincidencias: 0 | Tiempo: 0.01 ms

[3/3] G: Constante gravitacional
   Coincidencias: 0 | Tiempo: 0.01 ms
```

## Bloque de características

La demo cierra con el mismo número que la tabla de resultados del README (24-29 GB/s, GTX 1650), no con la cifra
de otra clase de GPU:

```
CARACTERÍSTICAS DE LA VERSIÓN COMPLETA:
   • Kernels CUDA optimizados con:
     - Memory coalescing avanzado
     - Warp shuffle operations
     - Shared memory optimizations
     - Texture memory para patrones
   • Throughput: 24-29 GB/s en una GTX 1650 (medido)
   • Manejo de archivos de 100+ GB
   • Análisis de distribución espacial
   • Búsqueda paralela multi-patrón
```

## Archivo propio

El binario acepta un archivo de dígitos como primer argumento y una secuencia como segundo; cualquier cosa
que no sea `0-9` se descarta al leer, así que los saltos de línea del archivo dan igual:

```sh
./src/scripts/constant_hunter_demo mis_digitos.txt
./src/scripts/constant_hunter_demo mis_digitos.txt 299792458
```
