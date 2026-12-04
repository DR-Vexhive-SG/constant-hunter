// constant_hunter_demo.cu - VERSIÓN DEMO PARA PORTFOLIO
// ====================================================
// Propósito: Demostrar arquitectura y habilidades CUDA
// Versión completa disponible bajo NDA/licencia comercial
// ====================================================
//
// Uso:
//   ./constant_hunter_demo                      # datos internos de pi, 3 constantes demo
//   ./constant_hunter_demo archivo.txt          # busca las 3 constantes en tu archivo de dígitos
//   ./constant_hunter_demo archivo.txt patron    # busca una secuencia concreta en tu archivo

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Configuración reducida para demostración
#define MAX_RESULTS_DEMO 1000
#define BLOCK_SIZE_DEMO 128
#define GRID_SIZE_DEMO 64

// =====================
// KERNEL DEMO (Versión simplificada)
// =====================
__global__ void search_kernel_demo(const char* text, long long text_len,
                                   const char* pattern, int pattern_len,
                                   int* results, int* results_count) {
    // Implementación básica para demostración
    // (Versión optimizada disponible bajo NDA)

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = gridDim.x * blockDim.x;

    for (long long i = idx; i <= text_len - pattern_len; i += stride) {
        int match = 1;

        // Búsqueda secuencial simple
        for (int j = 0; j < pattern_len; j++) {
            if (text[i + j] != pattern[j]) {
                match = 0;
                break;
            }
        }

        if (match) {
            int pos = atomicAdd(results_count, 1);
            if (pos < MAX_RESULTS_DEMO) {
                results[pos] = i;
            }
        }
    }
}

// =====================
// CONSTANTES DEMO (Versión reducida)
// =====================
struct DemoConstant {
    const char* name;
    const char* digits;
    const char* description;
};

DemoConstant demo_constants[] = {
    {"c", "299792458", "Velocidad de la luz"},
    {"h", "662607015", "Constante de Planck"},
    {"G", "667430", "Constante gravitacional"}
};

#define NUM_DEMO_CONSTANTS 3

// Dígitos internos de pi: la demo corre sin descargar nada
static const char* DEFAULT_DATA =
    "3141592653589793238462643383279502884197169399"
    "3751058209749445923078164062862089986280348253";

// =====================
// LECTURA DE DATOS
// =====================
// Lee un archivo de dígitos y descarta todo lo que no sea 0-9 (saltos de línea, espacios).
// Devuelve NULL si el archivo no se puede leer; el llamador usa entonces DEFAULT_DATA.
static char* read_digits_file(const char* path, size_t* length) {
    FILE* file = fopen(path, "rb");
    if (file == NULL) {
        fprintf(stderr, "Aviso: no se pudo abrir %s; se usan los dígitos internos de pi\n", path);
        return NULL;
    }

    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        fprintf(stderr, "Aviso: no se pudo leer %s; se usan los dígitos internos de pi\n", path);
        return NULL;
    }
    long size = ftell(file);
    rewind(file);
    if (size <= 0) {
        fclose(file);
        fprintf(stderr, "Aviso: %s está vacío; se usan los dígitos internos de pi\n", path);
        return NULL;
    }

    char* digits = (char*)malloc((size_t)size + 1);
    if (digits == NULL) {
        fclose(file);
        fprintf(stderr, "Error: sin memoria para %ld bytes\n", size);
        return NULL;
    }
    size_t read = fread(digits, 1, (size_t)size, file);
    fclose(file);

    size_t kept = 0;
    for (size_t i = 0; i < read; i++) {
        if (digits[i] >= '0' && digits[i] <= '9') digits[kept++] = digits[i];
    }
    digits[kept] = '\0';
    *length = kept;
    return digits;
}

// =====================
// FUNCIONES DEMO
// =====================
void demo_check_cuda_error(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        printf("Error CUDA en %s:%d\n", file, line);
        exit(1);
    }
}

#define DEMO_CUDA_CHECK(call) demo_check_cuda_error(call, __FILE__, __LINE__)

// =====================
// PROGRAMA PRINCIPAL DEMO
// =====================
int main(int argc, char** argv) {
    printf("\n========================================\n");
    printf("   CONSTANT HUNTER - DEMO VERSION\n");
    printf("   (Para evaluación técnica)\n");
    printf("========================================\n\n");

    printf("⚠️  ESTA ES UNA VERSIÓN DEMOSTRATIVA\n");
    printf("   • Muestra arquitectura básica\n");
    printf("   • NO incluye optimizaciones avanzadas\n");
    printf("   • Para versión completa, contactar\n");
    printf("========================================\n\n");

    // Datos: archivo del usuario si se indica, si no los dígitos internos
    char* file_data = NULL;
    size_t data_len = strlen(DEFAULT_DATA);
    const char* test_data = DEFAULT_DATA;
    if (argc > 1) {
        size_t file_len = 0;
        file_data = read_digits_file(argv[1], &file_len);
        if (file_data != NULL) {
            test_data = file_data;
            data_len = file_len;
        }
    }

    // Patrones: una secuencia concreta si se indica, si no las 3 constantes demo
    DemoConstant custom_constant = {"custom", "", "Patrón personalizado"};
    const DemoConstant* constants = demo_constants;
    int constant_count = NUM_DEMO_CONSTANTS;
    if (argc > 2) {
        custom_constant.digits = argv[2];
        constants = &custom_constant;
        constant_count = 1;
    }

    printf("Datos de prueba (%zu bytes)%s\n", data_len,
           file_data == NULL ? " [dígitos internos de pi]" : "");
    printf("Patrones: %d %s\n", constant_count,
           argc > 2 ? "secuencia personalizada" : "constantes físicas");
    printf("\nEjecutando búsqueda demo...\n");

    // Copiar datos a GPU
    char* d_data;
    DEMO_CUDA_CHECK(cudaMalloc((void**)&d_data, data_len));
    DEMO_CUDA_CHECK(cudaMemcpy(d_data, test_data, data_len, cudaMemcpyHostToDevice));

    // Buscar cada patrón
    for (int i = 0; i < constant_count; i++) {
        const DemoConstant* constant = &constants[i];

        printf("\n[%d/%d] %s: %s\n",
               i + 1, constant_count,
               constant->name,
               constant->description);

        int pattern_len = (int)strlen(constant->digits);

        // Preparar memoria para resultados
        int* d_results, *d_count;
        int h_count = 0;

        DEMO_CUDA_CHECK(cudaMalloc((void**)&d_results, MAX_RESULTS_DEMO * sizeof(int)));
        DEMO_CUDA_CHECK(cudaMalloc((void**)&d_count, sizeof(int)));
        DEMO_CUDA_CHECK(cudaMemcpy(d_count, &h_count, sizeof(int), cudaMemcpyHostToDevice));

        char* d_pattern;
        DEMO_CUDA_CHECK(cudaMalloc((void**)&d_pattern, pattern_len + 1));
        DEMO_CUDA_CHECK(cudaMemcpy(d_pattern, constant->digits,
                                  pattern_len + 1, cudaMemcpyHostToDevice));

        // Ejecutar kernel demo
        cudaEvent_t start, stop;
        DEMO_CUDA_CHECK(cudaEventCreate(&start));
        DEMO_CUDA_CHECK(cudaEventCreate(&stop));

        DEMO_CUDA_CHECK(cudaEventRecord(start));

        search_kernel_demo<<<GRID_SIZE_DEMO, BLOCK_SIZE_DEMO>>>(
            d_data, (long long)data_len, d_pattern, pattern_len, d_results, d_count
        );

        DEMO_CUDA_CHECK(cudaEventRecord(stop));
        DEMO_CUDA_CHECK(cudaEventSynchronize(stop));

        float time_ms = 0;
        DEMO_CUDA_CHECK(cudaEventElapsedTime(&time_ms, start, stop));

        // Recuperar resultados
        DEMO_CUDA_CHECK(cudaMemcpy(&h_count, d_count, sizeof(int), cudaMemcpyDeviceToHost));

        printf("   Coincidencias: %d | Tiempo: %.2f ms\n", h_count, time_ms);

        // Mostrar algunas posiciones si hay resultados
        if (h_count > 0) {
            int to_show = (h_count > 5) ? 5 : h_count;
            int* h_results = (int*)malloc((size_t)to_show * sizeof(int));
            if (h_results != NULL) {
                DEMO_CUDA_CHECK(cudaMemcpy(h_results, d_results,
                                          (size_t)to_show * sizeof(int), cudaMemcpyDeviceToHost));

                printf("   Primeras posiciones: ");
                for (int j = 0; j < to_show; j++) {
                    printf("%d ", h_results[j]);
                }
                if (h_count > to_show) printf("...");
                printf("\n");

                free(h_results);
            }
        }

        // Liberar memoria
        DEMO_CUDA_CHECK(cudaFree(d_pattern));
        DEMO_CUDA_CHECK(cudaFree(d_results));
        DEMO_CUDA_CHECK(cudaFree(d_count));
        DEMO_CUDA_CHECK(cudaEventDestroy(start));
        DEMO_CUDA_CHECK(cudaEventDestroy(stop));
    }

    // Limpieza
    DEMO_CUDA_CHECK(cudaFree(d_data));
    free(file_data);

    printf("\n========================================\n");
    printf("   DEMO COMPLETADA EXITOSAMENTE\n");
    printf("========================================\n\n");

    printf("CARACTERÍSTICAS DE LA VERSIÓN COMPLETA:\n");
    printf("   • Kernels CUDA optimizados con:\n");
    printf("     - Memory coalescing avanzado\n");
    printf("     - Warp shuffle operations\n");
    printf("     - Shared memory optimizations\n");
    printf("     - Texture memory para patrones\n");
    printf("   • Throughput: 24-29 GB/s en una GTX 1650 (medido)\n");
    printf("   • Manejo de archivos de 100+ GB\n");
    printf("   • Análisis de distribución espacial\n");
    printf("   • Búsqueda paralela multi-patrón\n\n");

    printf("CONTACTO PARA VERSIÓN COMPLETA:\n");
    printf("   • Procesos de contratación: NDA disponible\n");
    printf("   • Licencia comercial: contactar autor\n");
    printf("   • Email: vexhive@tuta.io\n");

    return 0;
}
