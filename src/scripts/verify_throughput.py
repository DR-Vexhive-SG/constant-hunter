#!/usr/bin/env python3
"""Falla si la documentación y las demos dejan de citar la misma cifra de throughput.

La única cifra de búsqueda medida en este repositorio es la de la GTX 1650. La
contradicción original no estaba en los markdown: el banner del binario imprimía
320-480 GB/s mientras la tabla decía 24-29 GB/s, así que este script vigila las
dos páginas y también los textos que las demos imprimen.

Regla: cualquier literal `N GB/s` o `N-M GB/s` en esas fuentes tiene que ser la
cifra medida, o llevar una marca de simulado en la misma línea. Un valor simulado
está permitido; un valor simulado presentado como medición, no.

Uso, desde la raíz del repositorio o desde cualquier directorio:

    python3 src/scripts/verify_throughput.py
"""

import re
import sys
from pathlib import Path

# Cifra publicada en la tabla de resultados del README (GTX 1650, medida).
THROUGHPUT = "24-29 GB/s"

# Páginas que deben citarla.
PAGES = ("README.md", "docs/DEMO_OUTPUT.md")

# Fuentes que la imprimen al usuario.
SOURCES = (
    "src/cuda/constant_hunter_demo.cu",
    "src/python/cuda_wrapper_demo.py",
    "src/python/gui_demo.py",
)

# `24-29 GB/s`, `25 GB/s`, `320-480 GB/s`; no captura un formato `{valor:.1f} GB/s`.
CLAIM = re.compile(r"\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?\s*GB/s")
# Marca que permite un número distinto del medido: `(simulado, no medido)`.
SIMULATED = re.compile(r"simulad[oa]|simulated", re.IGNORECASE)

ROOT = Path(__file__).resolve().parents[2]


def normalize(claim: str) -> str:
    """Unifica el guion y los espacios de una cifra para compararla con THROUGHPUT."""
    return re.sub(r"\s*[-–]\s*", "-", claim).replace("  ", " ").strip()


def check_pages(failures: list[str]) -> None:
    """Exige que cada página cite la cifra medida."""
    for name in PAGES:
        path = ROOT / name
        if not path.is_file():
            failures.append(f"{name}: no existe")
            continue
        if THROUGHPUT not in path.read_text(encoding="utf-8"):
            failures.append(f"{name}: no cita {THROUGHPUT}")


def check_sources(failures: list[str]) -> None:
    """Rechaza cualquier cifra impresa que no sea la medida ni esté marcada como simulada."""
    for name in SOURCES:
        path = ROOT / name
        if not path.is_file():
            failures.append(f"{name}: no existe")
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for match in CLAIM.finditer(line):
                claim = normalize(match.group(0))
                if claim == THROUGHPUT or SIMULATED.search(line) is not None:
                    continue
                failures.append(
                    f"{name}:{number}: imprime {claim!r}, que no es {THROUGHPUT!r} "
                    "y no está marcado como simulado",
                )


def main() -> int:
    """Comprueba páginas y fuentes, y devuelve 1 si alguna se contradice."""
    failures: list[str] = []
    check_pages(failures)
    check_sources(failures)

    if failures:
        print("verify-throughput: la documentación y las demos se contradicen", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        print(
            f"\nCifra medida: {THROUGHPUT}.\n"
            f"Si cambias el número, cambia THROUGHPUT en este script, README.md y docs/DEMO_OUTPUT.md a la vez;\n"
            "un valor simulado se permite solo si la misma línea lo dice (`simulado` o `simulated`).",
            file=sys.stderr,
        )
        return 1

    print(
        f"verify-throughput: README.md, docs/DEMO_OUTPUT.md y las demos citan {THROUGHPUT}",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
