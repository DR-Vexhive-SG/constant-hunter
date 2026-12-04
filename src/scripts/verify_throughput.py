#!/usr/bin/env python3
"""Falla si README.md y docs/DEMO_OUTPUT.md dejan de citar la misma cifra de throughput.

La única cifra de búsqueda medida en este repositorio es la de la GTX 1650. Si una
de las dos páginas cambia de número, la documentación se contradice, que es
exactamente lo que pasó cuando el banner decía 320-480 GB/s y la tabla 24-29 GB/s.

Uso, desde la raíz del repositorio o desde cualquier directorio:

    python3 src/scripts/verify_throughput.py
"""

import sys
from pathlib import Path

# Cifra publicada en la tabla de resultados del README (GTX 1650, medida).
THROUGHPUT = "24-29 GB/s"

ROOT = Path(__file__).resolve().parents[2]
FILES = ("README.md", "docs/DEMO_OUTPUT.md")


def main() -> int:
    """Comprueba ambas páginas y devuelve 1 si alguna perdió la cifra."""
    failures = []
    for name in FILES:
        path = ROOT / name
        if not path.is_file():
            failures.append(f"{name}: no existe")
            continue
        if THROUGHPUT not in path.read_text(encoding="utf-8"):
            failures.append(f"{name}: no cita {THROUGHPUT}")

    if failures:
        print("verify-throughput: la documentación se contradice", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        print(
            f"\nREADME.md y docs/DEMO_OUTPUT.md deben citar la cifra medida: {THROUGHPUT}\n"
            "Si cambiaste el número, cambia THROUGHPUT en este script y las dos páginas a la vez.",
            file=sys.stderr,
        )
        return 1

    print(f"verify-throughput: README.md y docs/DEMO_OUTPUT.md citan {THROUGHPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
