#!/usr/bin/env python3
"""Falla si la cifra de throughput documentada y las demos dejan de coincidir.

La cifra tiene un único origen: `src/scripts/throughput.json`. Este script la lee
de ahí, regenera la región marcada del README (`--write`) y comprueba que la
transcripción y las demos no imprimen otra cifra.

- README.md: región generada entre `<!-- throughput -->` y `<!-- /throughput -->`.
  `--write` la reescribe desde el origen; sin `--write`, si difiere, falla.
- docs/DEMO_OUTPUT.md y las fuentes de las demos: son evidencia, no se generan.
  Cualquier literal `N GB/s` o `N-M GB/s` tiene que ser la cifra del origen, o la
  misma línea tiene que decir que es un valor simulado.

Uso:

    python3 src/scripts/verify_throughput.py            # comprueba
    python3 src/scripts/verify_throughput.py --write    # regenera el README
"""

import json
import re
import sys
from pathlib import Path

# Único sitio donde se cambia la cifra medida.
ORIGIN = Path("src/scripts/throughput.json")

# Páginas con una región generada desde el origen.
GENERATED = ("README.md",)

# Evidencia y demos: se comprueban contra el origen, no se generan.
VALIDATED = (
    "docs/DEMO_OUTPUT.md",
    "src/cuda/constant_hunter_demo.cu",
    "src/python/cuda_wrapper_demo.py",
    "src/python/gui_demo.py",
)

MARKERS = re.compile(r"<!-- throughput -->(.*?)<!-- /throughput -->", re.DOTALL)
# `12-34 GB/s`, `12 GB/s`, `123-456 GB/s`; no captura un formato `{valor:.1f} GB/s`.
CLAIM = re.compile(r"\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?\s*GB/s")
# Marca que permite un número distinto del medido: `(simulado, no medido)`.
SIMULATED = re.compile(r"simulad[oa]|simulated", re.IGNORECASE)

ROOT = Path(__file__).resolve().parents[2]


def read_origin(failures: list[str]) -> str | None:
    """Devuelve la cifra del origen, o deja el fallo explicado y devuelve None."""
    path = ROOT / ORIGIN
    if not path.is_file():
        failures.append(f"{ORIGIN}: falta el origen de la cifra")
        return None
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        failures.append(f"{ORIGIN}: JSON inválido ({error.msg}, línea {error.lineno})")
        return None
    figure = settings.get("throughput") if isinstance(settings, dict) else None
    if not isinstance(figure, str) or figure.strip() == "":
        failures.append(f'{ORIGIN}: falta la clave "throughput" con la cifra')
        return None
    return figure.strip()


def normalize(claim: str) -> str:
    """Unifica el guion y los espacios de una cifra para compararla con el origen."""
    return re.sub(r"\s*[-–]\s*", "-", claim).replace("  ", " ").strip()


def check_generated(figure: str, failures: list[str], write: bool) -> list[str]:
    """Comprueba o regenera las regiones marcadas; devuelve las rutas escritas."""
    written: list[str] = []
    for name in GENERATED:
        path = ROOT / name
        if not path.is_file():
            failures.append(f"{name}: no existe")
            continue
        text = path.read_text(encoding="utf-8")
        if MARKERS.search(text) is None:
            failures.append(f"{name}: falta la región <!-- throughput -->…<!-- /throughput -->")
            continue
        if write:
            updated = MARKERS.sub(
                lambda match: f"<!-- throughput -->{figure}<!-- /throughput -->", text,
            )
            if updated != text:
                path.write_text(updated, encoding="utf-8")
                written.append(name)
            continue
        for match in MARKERS.finditer(text):
            if match.group(1).strip() != figure:
                line = text.count("\n", 0, match.start()) + 1
                failures.append(
                    f"{name}:{line}: la región dice {match.group(1).strip()!r}, "
                    f"el origen {figure!r} (corre --write)",
                )
    return written


def check_validated(figure: str, failures: list[str]) -> None:
    """Rechaza cualquier cifra de la evidencia o de las demos que no sea la del origen."""
    expected = normalize(figure)
    for name in VALIDATED:
        path = ROOT / name
        if not path.is_file():
            failures.append(f"{name}: no existe")
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for match in CLAIM.finditer(line):
                claim = normalize(match.group(0))
                if claim == expected or SIMULATED.search(line) is not None:
                    continue
                failures.append(
                    f"{name}:{number}: imprime {claim!r}, que no es {expected!r} "
                    "y no está marcado como simulado",
                )


def main() -> int:
    """Comprueba el origen, la región generada y la evidencia; devuelve 1 si algo difiere."""
    write = "--write" in sys.argv[1:]
    failures: list[str] = []
    figure = read_origin(failures)
    if figure is not None:
        written = check_generated(figure, failures, write)
        if write:
            for name in written:
                print(f"verify-throughput: {name} regenerado desde {ORIGIN}")
        else:
            check_validated(figure, failures)

    if failures:
        print("verify-throughput: la cifra de throughput se contradice", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        print(
            f"\nLa cifra vive solo en {ORIGIN}.\n"
            "Cámbiala ahí y corre `python3 src/scripts/verify_throughput.py --write` para regenerar el README.\n"
            "La transcripción y las demos no se generan: si la medición cambió, vuelve a capturar su salida real.",
            file=sys.stderr,
        )
        return 1

    if write:
        print(f"verify-throughput: README.md al día con {ORIGIN}")
    else:
        print(f"verify-throughput: README.md, la transcripción y las demos citan {figure}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
