# Makefile para la demo de Constant Hunter
# Compila src/cuda/constant_hunter_demo.cu; no necesita la versión completa.
#
#   make -C src/scripts              # compila la demo
#   make -C src/scripts run          # la ejecuta con los dígitos internos de pi
#   make -C src/scripts example      # busca una secuencia real en datasets/samples
#   make -C src/scripts ARCH=sm_86    # otra arquitectura de GPU (Ampere)

CC = nvcc
ARCH ?= sm_75
CFLAGS = -O2 -arch=$(ARCH)
SOURCE = ../cuda/constant_hunter_demo.cu
TARGET = constant_hunter_demo
SAMPLE = ../../datasets/samples/pi_sample.txt
EXAMPLE_PATTERN = 14159265
VERSION = demo-1.0

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(CC) $(CFLAGS) -o $(TARGET) $(SOURCE)
	@echo "========================================="
	@echo "   VERSIÓN DEMO COMPILADA: $(VERSION)"
	@echo "   Arquitectura: $(ARCH)"
	@echo "   (Solo para evaluación técnica)"
	@echo "========================================="

clean:
	rm -f $(TARGET)

run: $(TARGET)
	./$(TARGET)

# Ejemplo reproducible: 14159265 son las primeras cifras decimales de pi, así que la
# búsqueda devuelve una coincidencia real en datasets/samples/pi_sample.txt.
example: $(TARGET)
	./$(TARGET) $(SAMPLE) $(EXAMPLE_PATTERN)

# Meta-información para empleadores
info:
	@echo "========================================="
	@echo "   CONSTANT HUNTER - INFORMACIÓN TÉCNICA"
	@echo "========================================="
	@echo "ARQUITECTURA:"
	@echo "   • Paralelización masiva en GPU"
	@echo "   • Memoria jerárquica optimizada"
	@echo "   • Stream processing para datos grandes"
	@echo ""
	@echo "CARACTERÍSTICAS AVANZADAS (versión completa):"
	@echo "   • Multi-stream concurrente"
	@echo "   • Overlap copy/compute"
	@echo "   • Kernel fusion para reducciones"
	@echo "   • Async data prefetching"
	@echo ""
	@echo "CONTACTO PARA CÓDIGO COMPLETO:"
	@echo "   Disponible bajo NDA para entrevistas"
	@echo "   Email: vexhive@tuta.io"

.PHONY: all clean run example info
