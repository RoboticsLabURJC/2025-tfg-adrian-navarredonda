#!/usr/bin/env python3
"""
Une los datasets de los 9 circuitos (cada uno en sus dos sentidos) en tres splits
(train / valid / test) y etiqueta cada fotograma como giro a la izquierda, recto o giro
a la derecha segun `steer`.

Estructura esperada dentro de --root:

    Track1_0/                     Track 1 en un sentido
        Track1_0_dataset/         imagenes + CSV
    Track1_1/                     Track 1 en el otro sentido
        Track1_1_dataset/
    ...
    Track9_0/, Track9_1/

- El reparto es POR CIRCUITO: los dos sentidos de un circuito van siempre al mismo split.
  (Si un sentido estuviera en train y el otro en test, la red habria visto el mismo trazado.)
- No se balancea nada: el dataset conserva la distribucion real. El balanceo se hace al
  entrenar, solo sobre train.
- No se copian ni se tocan imagenes: solo se unen los CSV y se anaden columnas.

CSV de entrada (uno por recorrido), con estas columnas:
    rgb_path, mask_path, mask_fs_path, cones_ohe, bb_box_ohe, spline_ohe,
    timestamp, throttle, steer, brake, speed

Columnas que se anaden:
    experiment_id  Track1_0 para un sentido, Track1_1 para el otro, ... Track9_1
    split          train | valid | test
    maneuver       0 unknown, 1 left_curve, 2 straight, 3 right_curve   [ids del dataset de referencia]
    maneuver_name  el nombre de la clase

Salida (en --out):
    train.csv, valid.csv, test.csv, summary.txt

Ejemplo:
    python build_pilotnet_dataset.py --root /ruta/a/los/datasets --out pilotnet_dataset
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# Configuracion
# ------------------------------------------------------------------
SPLITS = {
    "train": [1, 2, 5, 7, 9],
    "valid": [3, 8],
    "test": [4, 6],
}
DIRECTIONS = (0, 1)

RUN_DIR = "Track{n}_{d}"                    # carpeta de cada recorrido (un circuito en un sentido)
DATASET_SUBDIR = "Track{n}_{d}_dataset"     # dentro de la anterior: imagenes + CSV

PATH_COLS = ["rgb_path", "mask_path", "mask_fs_path", "cones_ohe", "bb_box_ohe", "spline_ohe"]
REQUIRED_COLS = PATH_COLS + ["timestamp", "throttle", "steer", "brake", "speed"]

# mismos ids y nombres que el dataset urjc-deepracer/carla-expert-racing
MANEUVER_NAMES = {0: "unknown", 1: "left_curve", 2: "straight", 3: "right_curve"}


# ------------------------------------------------------------------
# Etiquetado
# ------------------------------------------------------------------
def label_maneuver(steer, threshold):
    """
    steer >  threshold  -> 3 right_curve   (en CARLA, steer positivo = derecha)
    steer < -threshold  -> 1 left_curve
    resto               -> 2 straight      (|steer| == threshold cuenta como recto)
    steer sin valor     -> 0 unknown
    """
    steer = np.asarray(steer, dtype=float)
    out = np.select(
        [np.isnan(steer), steer > threshold, steer < -threshold],
        [0, 3, 1],
        default=2,
    )
    return out.astype(np.int8)


# ------------------------------------------------------------------
# Localizacion de los recorridos
# ------------------------------------------------------------------
def find_runs(root):
    """
    Devuelve [(circuito, sentido, carpeta_del_dataset)] para todos los recorridos esperados.
    Si falta alguno, los lista todos a la vez y termina.
    """
    runs, missing = [], []
    for circuits in SPLITS.values():
        for n in circuits:
            for d in DIRECTIONS:
                run = RUN_DIR.format(n=n, d=d)
                dataset_dir = root / run / DATASET_SUBDIR.format(n=n, d=d)
                if dataset_dir.is_dir():
                    runs.append((n, d, dataset_dir))
                else:
                    missing.append(str(dataset_dir))
    if missing:
        print("ERROR: faltan estas carpetas:", file=sys.stderr)
        for m in missing:
            print(f"  {m}", file=sys.stderr)
        sys.exit(1)
    return runs


def find_csv(dataset_dir, csv_name):
    if csv_name:
        path = dataset_dir / csv_name
        if not path.is_file():
            raise FileNotFoundError(f"No existe {path}")
        return path
    candidates = sorted(dataset_dir.glob("*.csv"))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(f"No hay ningun CSV en {dataset_dir}")
    raise FileNotFoundError(
        f"Hay varios CSV en {dataset_dir}: {[c.name for c in candidates]}. Deja uno solo en la carpeta, "
        f"o usa --csv-name si el CSV se llama igual en todos los recorridos."
    )


# ------------------------------------------------------------------
# Lectura de cada recorrido
# ------------------------------------------------------------------
def detect_base(df, csv_path, root):
    """
    Carpeta contra la que hay que resolver las rutas relativas del CSV. Se prueba con una ruta
    de ejemplo: la carpeta del CSV, su carpeta madre, --root y el directorio actual.
    """
    sample = next((p for p in df["rgb_path"] if isinstance(p, str) and p.strip()), None)
    default = csv_path.parent
    if sample is None or Path(sample).is_absolute():
        return default
    for base in (csv_path.parent, csv_path.parent.parent, root, Path.cwd()):
        if (base / sample).exists():
            return base
    return default


def _absolute(p, base):
    if pd.isna(p) or str(p).strip() == "":
        return ""
    p = Path(str(p))
    return str(p if p.is_absolute() else (base / p).resolve())


def load_run(n, d, csv_path, split, root):
    df = pd.read_csv(csv_path)

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path}: faltan las columnas {missing}")

    base = detect_base(df, csv_path, root)
    for col in PATH_COLS:
        df[col] = df[col].map(lambda p: _absolute(p, base))

    df["experiment_id"] = f"Track{n}_{d}"      # Track1_0 = un sentido, Track1_1 = el otro
    df["circuit"] = f"Track{n}"                # solo para comprobar el reparto y el resumen; no se escribe
    df["direction"] = d                        # idem
    df["split"] = split
    return df, base


# ------------------------------------------------------------------
# Resumen
# ------------------------------------------------------------------
def distribution_table(df, group_cols):
    counts = (
        df.groupby(group_cols + ["maneuver"]).size().unstack("maneuver", fill_value=0)
        .reindex(columns=[1, 2, 3, 0], fill_value=0)
    )
    counts.columns = ["left", "straight", "right", "unknown"]
    counts.insert(0, "frames", counts.sum(axis=1))          # frames = todas las filas, incluidas las unknown
    pct = counts[["left", "straight", "right"]].div(counts["frames"], axis=0) * 100
    pct.columns = ["%left", "%straight", "%right"]
    return pd.concat([counts, pct.round(1)], axis=1)


# ------------------------------------------------------------------
# Principal
# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True,
                    help="ruta que contiene las carpetas Track1_0, Track1_1, ... Track9_1")
    ap.add_argument("--out", type=Path, default=Path("pilotnet_dataset"), help="carpeta de salida")
    ap.add_argument("--csv-name", default=None,
                    help="nombre del CSV dentro de cada carpeta *_dataset (por defecto, el unico CSV que haya)")
    ap.add_argument("--steer-threshold", type=float, default=0.1, help="umbral de |steer| para curva (por defecto 0.1)")
    ap.add_argument("--relative-paths", action="store_true", help="escribir las rutas relativas a --out (por defecto, absolutas)")
    ap.add_argument("--check-files", action="store_true", help="comprobar que existen todos los ficheros referenciados")
    args = ap.parse_args()

    root = args.root.resolve()
    if not root.is_dir():
        sys.exit(f"ERROR: --root no existe: {root}")

    split_of = {n: split for split, circuits in SPLITS.items() for n in circuits}
    runs = find_runs(root)

    args.out.mkdir(parents=True, exist_ok=True)
    frames = []
    for n, d, dataset_dir in runs:
        csv_path = find_csv(dataset_dir, args.csv_name)
        df, base = load_run(n, d, csv_path, split_of[n], root)
        # dentro de un recorrido: orden temporal, sin barajar (barajar se hace al entrenar)
        df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
        frames.append(df)
        note = "" if base == csv_path.parent else f"  [rutas relativas a {base}]"
        print(f"  Track{n}_{d} -> {split_of[n]:5s}  {len(df):6d} fotogramas  ({csv_path.name}){note}")

    all_df = pd.concat(frames, ignore_index=True)
    all_df["maneuver"] = label_maneuver(all_df["steer"], args.steer_threshold)
    all_df["maneuver_name"] = all_df["maneuver"].map(MANEUVER_NAMES)

    # un circuito no puede estar en dos splits (y por tanto sus dos sentidos tampoco)
    shared = all_df.groupby("circuit")["split"].nunique()
    assert (shared == 1).all(), "un circuito aparece en mas de un split"

    # ficheros referenciados
    if args.check_files:
        bad = 0
        for col in PATH_COLS:
            exists = all_df[col].map(lambda p: p != "" and os.path.exists(p))
            n_missing = int((~exists).sum())
            if n_missing:
                bad += n_missing
                by_run = all_df.loc[~exists].groupby("experiment_id").size().to_dict()
                print(f"  FALTAN {n_missing} ficheros en '{col}': {by_run}")
        if bad:
            print(f"ERROR: {bad} ficheros referenciados no existen.")
            sys.exit(1)
        print("  Todos los ficheros referenciados existen.")

    if args.relative_paths:
        for col in PATH_COLS:
            all_df[col] = all_df[col].map(lambda p: os.path.relpath(p, args.out) if p else "")

    # escritura
    out_cols = PATH_COLS + ["timestamp", "throttle", "steer", "brake", "speed",
                            "experiment_id", "split", "maneuver", "maneuver_name"]
    internal = {"circuit", "direction"}
    out_cols += [c for c in all_df.columns if c not in out_cols and c not in internal]   # columnas extra de los CSV originales
    for split in SPLITS:
        all_df[all_df["split"] == split][out_cols].to_csv(args.out / f"{split}.csv", index=False)

    lines = [
        f"Umbral de steer: +-{args.steer_threshold}",
        f"Circuitos por split: {SPLITS}  (los dos sentidos de cada circuito, juntos)",
        "",
        "== Por split ==",
        distribution_table(all_df, ["split"]).loc[list(SPLITS)].to_string(),
        "",
        "== Por circuito ==",
        distribution_table(all_df, ["split", "circuit"]).to_string(),
        "",
        "== Por recorrido (circuito + sentido) ==",
        distribution_table(all_df, ["split", "experiment_id"]).to_string(),
    ]
    summary = "\n".join(lines)
    (args.out / "summary.txt").write_text(summary + "\n")
    print("\n" + summary)
    print(f"\nEscrito en {args.out.resolve()}")


if __name__ == "__main__":
    main()