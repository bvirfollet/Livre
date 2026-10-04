"""Scanner du registre de méta-information sur les hypothèses de code
(2026-09-30, proposition Bertrand — cf. docs/DevPlan.md, spike interface
encodeur/décodeur, audit du 2026-09-30).

Parcourt `src/` et `scripts/`, extrait de chaque docstring de fonction
les blocs `PORTÉE:`/`INVALIDE_SI:` (convention proposée le 2026-09-30),
et génère `docs/assumptions_registry.md` — un sous-produit du code, pas
une source de vérité séparée à maintenir à la main : régénérer ce
fichier après toute modification de docstring suffit à le tenir à jour.

Usage prévu : avant de réutiliser une fonction existante dans un nouveau
contexte, consulter son entrée dans ce registre (ou directement son
docstring) et confirmer que les conditions `INVALIDE_SI` ne s'appliquent
pas — le déclencheur qui a manqué le 2026-09-28 lors de la réutilisation
de `build_layer_operators` pour l'interface encodeur/décodeur.

    python scripts/scan_assumptions.py [--check]

`--check` : n'écrit rien, sort en erreur (code 1) si le registre généré
diffère du fichier existant — utile pour vérifier qu'il n'est pas resté
périmé après une modification de docstring.
"""

import argparse
import ast
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCAN_DIRS = ["src", "scripts"]
OUTPUT_PATH = os.path.join(ROOT, "docs", "assumptions_registry.md")

PORTEE_RE = re.compile(r"PORTÉE:\s*(.*?)(?=\n\s*INVALIDE_SI:|\Z)", re.DOTALL)
INVALIDE_RE = re.compile(r"INVALIDE_SI:\s*(.*?)\Z", re.DOTALL)


def clean_block(text: str) -> str:
    lines = [line.strip() for line in text.strip().splitlines()]
    return " ".join(line for line in lines if line)


def extract_from_docstring(docstring: str):
    if not docstring or "PORTÉE:" not in docstring:
        return None
    portee_match = PORTEE_RE.search(docstring)
    invalide_match = INVALIDE_RE.search(docstring)
    portee = clean_block(portee_match.group(1)) if portee_match else None
    invalide_si = clean_block(invalide_match.group(1)) if invalide_match else None
    if portee is None and invalide_si is None:
        return None
    return portee, invalide_si


def scan_file(path: str):
    with open(path, encoding="utf-8") as f:
        source = f.read()
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as e:
        print(f"  (ignoré, erreur de syntaxe : {path}: {e})", file=sys.stderr)
        return []

    entries = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            docstring = ast.get_docstring(node)
            extracted = extract_from_docstring(docstring)
            if extracted is not None:
                portee, invalide_si = extracted
                entries.append({
                    "name": node.name,
                    "lineno": node.lineno,
                    "portee": portee,
                    "invalide_si": invalide_si,
                })
    return entries


def scan_all():
    results = {}
    for scan_dir in SCAN_DIRS:
        full_dir = os.path.join(ROOT, scan_dir)
        if not os.path.isdir(full_dir):
            continue
        for dirpath, dirnames, filenames in os.walk(full_dir):
            dirnames[:] = [d for d in dirnames if d not in (".venv", "__pycache__")]
            for filename in sorted(filenames):
                if not filename.endswith(".py"):
                    continue
                full_path = os.path.join(dirpath, filename)
                entries = scan_file(full_path)
                if entries:
                    rel_path = os.path.relpath(full_path, ROOT)
                    results[rel_path] = entries
    return results


def render_markdown(results) -> str:
    lines = [
        "# Registre des hypothèses de conception — généré automatiquement",
        "",
        "Ne pas éditer à la main : régénérer via `python scripts/scan_assumptions.py` "
        "après toute modification des blocs `PORTÉE:`/`INVALIDE_SI:` dans les docstrings "
        "(cf. `docs/DevPlan.md`, audit du 2026-09-30).",
        "",
        "**Usage** : avant de réutiliser une fonction existante dans un nouveau "
        "contexte, chercher son entrée ci-dessous et confirmer qu'aucune condition "
        "`INVALIDE_SI` ne s'applique au nouvel usage.",
        "",
    ]
    for rel_path in sorted(results):
        lines.append(f"## `{rel_path}`")
        lines.append("")
        for entry in sorted(results[rel_path], key=lambda e: e["lineno"]):
            lines.append(f"### `{entry['name']}` (ligne {entry['lineno']})")
            if entry["portee"]:
                lines.append(f"- **Portée** : {entry['portee']}")
            if entry["invalide_si"]:
                lines.append(f"- **Invalide si** : {entry['invalide_si']}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true",
                         help="ne rien écrire, échoue si le registre généré diffère du fichier existant")
    args = parser.parse_args()

    results = scan_all()
    total_entries = sum(len(v) for v in results.values())
    rendered = render_markdown(results)

    if args.check:
        existing = ""
        if os.path.exists(OUTPUT_PATH):
            with open(OUTPUT_PATH, encoding="utf-8") as f:
                existing = f.read()
        if existing != rendered:
            print("Le registre est périmé — relancer sans --check pour le régénérer.", file=sys.stderr)
            sys.exit(1)
        print(f"OK — registre à jour ({total_entries} entrées).")
        return

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(rendered)
    print(f"{total_entries} entrées trouvées dans {len(results)} fichier(s).")
    print(f"Registre écrit : {os.path.relpath(OUTPUT_PATH, ROOT)}")


if __name__ == "__main__":
    main()
