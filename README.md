# Constant Hunter

![License](https://img.shields.io/badge/license-portfolio%20only-red)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![CUDA](https://img.shields.io/badge/CUDA-13.1-76B900)
[![Demo CI](https://github.com/DR-Vexhive-SG/constant-hunter/actions/workflows/demo.yml/badge.svg)](https://github.com/DR-Vexhive-SG/constant-hunter/actions/workflows/demo.yml)

Motor de búsqueda en GPU (CUDA) para localizar las cifras de constantes físicas dentro de datasets masivos
de dígitos: π, e, √2, o cualquier secuencia que generes.

![Búsqueda de constantes sobre 10^9 dígitos de π](https://github.com/user-attachments/assets/202c404d-84be-4b2b-b566-a7d947861a52)

> **Este repositorio es una demostración.** La implementación optimizada —kernels completos, multi-GPU,
> streaming de archivos de 100+ GB— **no** está aquí: se revisa bajo NDA o con licencia comercial. Ver
> [LICENSE](LICENSE) y [Full_version.md](Full_version.md).

## ¿Por qué Constant Hunter?

Una constante física se puede escribir como una secuencia de dígitos: `c = 299792458`. Buscar esa secuencia
en los primeros 10^9 dígitos de π es una búsqueda de patrón exacto sobre ~1 GB de texto, repetida para cada
constante.

- En CPU se recorre el archivo una vez por constante, y cada pasada se mide en minutos.
- En GPU el mismo trabajo es un barrido paralelo: el límite deja de ser el cómputo y pasa a ser el **ancho de
  banda de memoria**. Ahí está el trabajo interesante: accesos coalescidos, ocupación, overlap de copia y
  cómputo.

Este repositorio es mi exploración de ese problema: qué tan rápido se pueden leer 1 GB de dígitos, comparar
varias decenas de patrones y devolver todas las posiciones de coincidencia.

## Qué incluye la demo y qué no

| | Demo (este repositorio) | Versión completa (bajo NDA) |
|---|---|---|
| Kernels CUDA | `src/cuda/search_kernel.cu` y `constant_hunter_demo.cu`: comparación dígito a dígito, sin optimizar | coalescing, warp shuffle, shared/texture memory, multi-stream |
| Rendimiento | no representativo: la muestra de entrada son 52 B | <!-- throughput -->24-29 GB/s<!-- /throughput --> en GTX 1650: 1 GB en 0.88 s |
| Constantes | `c`, `h`, `G` en el binario; 12 en `src/python/constants_info.py` | 50+ |
| GUI | PyQt6 con motor simulado (`src/python/gui_demo.py`) | motor CUDA real |
| Escala | un archivo que cabe en memoria | `>2.5 GB` por chunks, multi-GPU |
| Compilación | `make`/`nvcc` sobre un `.cu` | `CMake` sobre `full_pi_search_enhanced.cu` |

Lo que sí se puede estudiar aquí: la partición host/device, el reparto de resultados con `atomicAdd`, el
wrapper de Python y la GUI multi-hilo.

## Resultados medidos

Log real de la versión completa, NVIDIA GTX 1650, archivo de π de **1.000.000.002 bytes**:

| Etapa | Tiempo | Ritmo |
|---|---|---|
| Cargar el archivo en RAM | 0.43 s | 2.236 MB/s |
| Copiar a GPU (H2D) | 0.08 s | 11.60 GB/s |
| Buscar 9 constantes (32-38 ms cada una) | 0.31 s | <!-- throughput -->24-29 GB/s<!-- /throughput --> · 188-236 GFLOPS |
| **Total** | **0.879 s** | |

Coincidencias en esa muestra: `c` (1), `k` (101) y `G` (952); las demás constantes no aparecen. La salida
completa está en [Full_version.md](Full_version.md).

Todas las cifras de rendimiento de este repositorio son las de esa máquina: si algún día aparece un número de
otra clase de GPU, irá etiquetado con su hardware, nunca como si fuera la misma medición.

La demo no mide rendimiento, pero sí recorre el camino completo: `make -C src/scripts example` encuentra la
secuencia `14159265` en `datasets/samples/pi_sample.txt`, en la posición 1 y en **0.21 ms**. La salida real de
las dos ejecuciones está en [docs/DEMO_OUTPUT.md](docs/DEMO_OUTPUT.md).

## Cómo funciona

```
Host (CPU)                         Device (GPU)
──────────                         ────────────
leer datos          ──H2D──▶        memoria global
preparar patrones   ──copia──▶      parámetros
lanzar kernel       ─────────▶      un patrón por lanzamiento
recoger resultados  ◀──D2H───       posiciones (atomicAdd)
```

- El host hace la E/S y prepara las secuencias; el device solo compara.
- En el benchmark completo cada patrón usa un lanzamiento propio con `224 bloques × 512 hilos`.
- La demo usa `64 bloques × 128 hilos` y guarda hasta `1000` resultados: es una versión reducida del mismo
  esquema, no un kernel distinto.

## Compilar y ejecutar

Probado en Fedora 44, CUDA 13.1 y NVIDIA GTX 1650 (`sm_75`).

### Demo CUDA (verificado)

```sh
# requiere nvcc (CUDA Toolkit) y una GPU NVIDIA
make -C src/scripts             # compila src/cuda/constant_hunter_demo.cu
make -C src/scripts run         # 3 constantes sobre los dígitos internos de pi
make -C src/scripts example     # una coincidencia real en datasets/samples/pi_sample.txt
make -C src/scripts ARCH=sm_86   # otra arquitectura de GPU (Ampere)
```

Sin `make`:

```sh
nvcc -O2 -arch=sm_75 -o constant_hunter_demo src/cuda/constant_hunter_demo.cu
./constant_hunter_demo                                         # dígitos internos, 3 constantes
./constant_hunter_demo datasets/samples/pi_sample.txt 14159265  # archivo y secuencia propios
```

`sm_75` corresponde a Turing (GTX 16xx, RTX 20xx); usa `ARCH=` o `-arch=` con la tuya (`sm_86` Ampere,
`sm_89` Ada, `sm_90` Hopper).

La CI (`.github/workflows/demo.yml`) compila la demo para `sm_75` en un runner **sin GPU** —la arquitectura se
elige al compilar, no al ejecutar— y falla si la cifra deja de coincidir con su origen, `src/scripts/throughput.json`:
la región marcada de este README se genera desde ahí, y la transcripción de
[docs/DEMO_OUTPUT.md](docs/DEMO_OUTPUT.md) y los textos de `src/cuda/constant_hunter_demo.cu`,
`src/python/cuda_wrapper_demo.py` y `src/python/gui_demo.py` se comprueban contra el mismo valor (un valor
simulado solo se acepta si la misma línea dice que lo es). Para cambiar la cifra: edita el origen, corre
`python3 src/scripts/verify_throughput.py --write` para regenerar el README, y vuelve a capturar la
salida real de la demo, que es evidencia y no se puede generar:

```sh
python3 src/scripts/verify_throughput.py           # comprueba
python3 src/scripts/verify_throughput.py --write   # regenera el README desde el origen
```

### GUI (PyQt6, motor simulado)

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements_updated.txt
python src/python/launch_demo.py     # aviso de licencia, luego la ventana
```

`gui_demo.py` simula los tiempos de búsqueda y los resultados; no ejecuta CUDA.

### Versión completa (no incluida)

`CMakeLists.txt` compila `src/cuda/full_pi_search_enhanced.cu`, que no está en este repositorio: `cmake`
falla aquí a propósito.

## Constantes incluidas

De `src/python/constants_info.py`, con las cifras decimales firmadas y sin punto:

| Clave | Constante | Dígitos | Longitud |
|---|---|---|---|
| `c` | Velocidad de la luz en vacío | 299792458 | 9 |
| `h` | Constante de Planck | 662607015 | 9 |
| `hbar` | Constante de Planck reducida (ħ) | 1054571817 | 10 |
| `G` | Constante gravitacional | 667430 | 6 |
| `k` | Constante de Boltzmann | 1380649 | 7 |
| `mu0` | Permeabilidad magnética del vacío | 125663706127 | 12 |
| `epsilon0` | Permitividad eléctrica del vacío | 88541878188 | 11 |
| `sigma` | Constante de Stefan-Boltzmann | 5670374419 | 10 |
| `Z0` | Impedancia característica del vacío | 376730313412 | 12 |
| `alpha` | Constante de estructura fina | 729735257 | 9 |
| `phi` | Número áureo (φ) | 161803398 | 9 |
| `avogadro` | Número de Avogadro | 602214076 | 9 |

La GUI también admite secuencias propias (búsqueda personalizada).

## Datasets

`datasets/samples/` trae tres archivos de 52 B (`pi_sample.txt`, `e_sample.txt`, `sqrt2_sample.txt`) para
que la demo corra sin descargas. Los datasets grandes no están en el repositorio (`datasets/*.txt` está en
`.gitignore`): genera los tuyos con `y-cruncher` o `mpmath` y pásalos como primer argumento
(`./constant_hunter_demo archivo.txt [secuencia]`); al leer se descarta todo lo que no sea `0-9`.

## Licencia

**Licencia de portafolio técnico — uso restringido.** No es software libre: el código se puede leer,
compilar y ejecutar para evaluar el trabajo o en una revisión técnica, pero no se puede usar comercialmente,
redistribuir, modificar ni someter a ingeniería inversa. Los términos completos están en [LICENSE](LICENSE).

Por eso este repositorio no acepta pull requests: es una muestra técnica, no un proyecto comunitario.

## Contacto

`vexhive@tuta.io` — revisiones de código, demostraciones y licencias comerciales de la versión completa.

## Roadmap

- Multi-GPU: repartir el archivo entre varias tarjetas.
- Streaming: leer por chunks archivos de 100+ GB en lugar de cargarlos en RAM.
- Búsqueda multi-patrón en un solo kernel (hoy es un lanzamiento por patrón).
- Publicar benchmarks reproducibles de la demo, no solo de la versión completa.
