#!/usr/bin/env python3
"""Combine the 9 CARLA circuits, balance splits, and write dataset-relative image paths."""
import argparse, math, os, sys
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd

SPLITS = {"train": [1, 2, 5, 7, 9], "valid": [3, 8], "test": [4, 6]}
DIRECTIONS = (0, 1)
RUN_DIR = "Track{n}_{d}"
DATASET_SUBDIR = "Track{n}_{d}_dataset"
TRAIN_PCT, VAL_PCT, TEST_PCT = 70, 15, 15
assert TRAIN_PCT + VAL_PCT + TEST_PCT == 100 and VAL_PCT == TEST_PCT
PATH_COLS = ["rgb_path", "mask_path", "mask_fs_path", "cones_ohe", "bb_box_ohe", "spline_ohe"]
REQUIRED_COLS = PATH_COLS + ["timestamp", "throttle", "steer", "brake", "speed"]
MANEUVER_NAMES = {0: "unknown", 1: "left_curve", 2: "straight", 3: "right_curve"}
CLASSES = (1, 2, 3)
OUTPUT_PATH_PREFIX = Path("../../../../scripts/carla_scripts/logs")


def label_maneuver(steer, threshold):
    steer = np.asarray(steer, dtype=float)
    return np.select([np.isnan(steer), steer > threshold, steer < -threshold], [0, 3, 1], default=2).astype(np.int8)



def find_runs(root):
    runs, missing = [], []
    for circuits in SPLITS.values():
        for n in circuits:
            for d in DIRECTIONS:
                run = RUN_DIR.format(n=n, d=d)
                dataset_dir = root / run / DATASET_SUBDIR.format(n=n, d=d)
                if dataset_dir.is_dir(): runs.append((n, d, dataset_dir))
                else: missing.append(str(dataset_dir))
    if missing:
        print("ERROR: faltan estas carpetas:", file=sys.stderr)
        for m in missing: print(f"  {m}", file=sys.stderr)
        sys.exit(1)
    return runs



def find_csv(dataset_dir, csv_name):
    if csv_name:
        path = dataset_dir / csv_name
        if not path.is_file(): raise FileNotFoundError(f"No existe {path}")
        return path
    candidates = sorted(dataset_dir.glob("*.csv"))
    if len(candidates) == 1: return candidates[0]
    if not candidates: raise FileNotFoundError(f"No hay ningun CSV en {dataset_dir}")
    raise FileNotFoundError(f"Hay varios CSV en {dataset_dir}: {[c.name for c in candidates]}. Usa --csv-name.")



def original_file_path(p, dataset_dir):
    """Resolve input paths; leading slash in CSV paths is treated as dataset-relative (e.g. /rgb/a.png)."""
    if pd.isna(p) or str(p).strip() == "": return ""
    raw = str(p).strip()
    path = Path(raw)
    if path.is_absolute():
        # If it is a real absolute path, use it; otherwise interpret /rgb/... as dataset-relative.
        if path.exists(): return str(path.resolve())
        path = Path(raw.lstrip("/"))
    return str((dataset_dir / path).resolve())



def build_output_path(original_path, experiment_id, column):
    """Build the required relative path and preserve or add the correct extension."""
    if pd.isna(original_path) or str(original_path).strip() == "":
        return ""

    path = Path(str(original_path).strip().lstrip("/"))

    if path.parts and path.parts[0] == f"{experiment_id}_dataset":
        path = Path(*path.parts[1:])

    if column in ("cones_ohe", "bb_box_ohe", "spline_ohe") and path.suffix == "":
        path = path.with_suffix(".npy")

    return (OUTPUT_PATH_PREFIX / experiment_id / f"{experiment_id}_dataset" / path).as_posix()



def load_run(n, d, csv_path, split, dataset_dir):
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing: raise ValueError(f"{csv_path}: faltan las columnas {missing}")
    experiment_id = f"Track{n}_{d}"
    # Keep source paths until optional checking is performed; rewrite only after sampling.
    df["experiment_id"] = experiment_id
    df["circuit"] = f"Track{n}"
    df["split"] = split
    df["_dataset_dir"] = str(dataset_dir)
    return df



def plan_sizes(pools):
    class_counts = {s: {c: int((pools[s].maneuver == c).sum()) for c in CLASSES} for s in ("valid", "test")}
    train_per_k = Fraction(3 * (100 - 2 * VAL_PCT), VAL_PCT)
    limits = {"valid": min(class_counts["valid"].values()), "test": min(class_counts["test"].values()),
             "train": math.floor(Fraction(len(pools["train"])) / train_per_k)}
    k = min(limits.values())
    n_train = int(round(train_per_k * k))
    return k, n_train, limits, class_counts



def sample_split(pool, split, k, n_train, rng):
    if split == "train":
        ids = rng.choice(pool.index.to_numpy(), size=n_train, replace=False)
        return pool.loc[ids]
    parts = []
    for c in CLASSES:
        ids = pool.index[pool.maneuver == c].to_numpy()
        parts.append(pool.loc[rng.choice(ids, size=k, replace=False)])
    return pd.concat(parts)



def distribution_table(df, group_cols):
    counts = df.groupby(group_cols + ["maneuver"]).size().unstack("maneuver", fill_value=0).reindex(columns=list(CLASSES), fill_value=0)
    counts.columns = ["left", "straight", "right"]
    counts.insert(0, "frames", counts.sum(axis=1))
    pct = counts[["left", "straight", "right"]].div(counts["frames"], axis=0) * 100
    pct.columns = ["%left", "%straight", "%right"]
    return pd.concat([counts, pct.round(1)], axis=1)



def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True, help="Carpeta con Track1_0, Track1_1, ... Track9_1")
    ap.add_argument("--out", type=Path, default=Path("pilotnet_dataset"))
    ap.add_argument("--csv-name", default=None, help="Nombre del CSV en cada *_dataset")
    ap.add_argument("--steer-threshold", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-files", action="store_true", help="Comprobar archivos originales de los fotogramas conservados")
    args = ap.parse_args()
    root = args.root.resolve()
    if not root.is_dir(): sys.exit(f"ERROR: --root no existe: {root}")
    split_of = {n: split for split, circuits in SPLITS.items() for n in circuits}
    runs = find_runs(root)
    args.out.mkdir(parents=True, exist_ok=True)
    frames = []
    dataset_dirs = {}
    for n, d, dataset_dir in runs:
        csv_path = find_csv(dataset_dir, args.csv_name)
        df = load_run(n, d, csv_path, split_of[n], dataset_dir)
        dataset_dirs[f"Track{n}_{d}"] = dataset_dir
        frames.append(df)
        print(f"  Track{n}_{d} -> {split_of[n]:5s} {len(df):6d} fotogramas ({csv_path.name})")
    all_df = pd.concat(frames, ignore_index=True)
    all_df["maneuver"] = label_maneuver(all_df["steer"], args.steer_threshold)
    all_df["maneuver_name"] = all_df["maneuver"].map(MANEUVER_NAMES)
    n_unknown = int((all_df["maneuver"] == 0).sum())
    labeled = all_df[all_df["maneuver"] != 0]
    pools = {s: labeled[labeled["split"] == s] for s in SPLITS}
    k, n_train, limits, class_counts = plan_sizes(pools)
    if k == 0:
        print("\nERROR: no se puede equilibrar; falta algun tipo de giro en valid o test:", file=sys.stderr)
        for s in ("valid", "test"):
            zero = [MANEUVER_NAMES[c] for c, v in class_counts[s].items() if v == 0]
            if zero: print(f"  {s}: sin fotogramas de {zero} (disponibles: { {MANEUVER_NAMES[c]: v for c, v in class_counts[s].items()} })", file=sys.stderr)
        if limits["train"] == 0: print(f"  train: {len(pools['train'])} fotogramas etiquetados, insuficientes", file=sys.stderr)
        sys.exit(1)
    rng = np.random.default_rng(args.seed)
    kept = {}
    for s in SPLITS:
        part = sample_split(pools[s], s, k, n_train, rng)
        kept[s] = part.sort_values(["experiment_id", "timestamp"], kind="stable")
    final = pd.concat([kept[s] for s in SPLITS], ignore_index=True)
    assert (final.groupby("circuit")["split"].nunique() == 1).all(), "un circuito aparece en mas de un split"
    # Check source images BEFORE rewriting paths, using the actual dataset folders.
    if args.check_files:
        bad = 0
        for col in PATH_COLS:
            exists = final.apply(lambda row: bool(row[col]) and os.path.exists(original_file_path(row[col], dataset_dirs[row["experiment_id"]])), axis=1)
            n_missing = int((~exists).sum())
            if n_missing:
                bad += n_missing
                by_run = final.loc[~exists].groupby("experiment_id").size().to_dict()
                print(f"  FALTAN {n_missing} ficheros en '{col}': {by_run}")
        if bad:
            print("ERROR: ficheros originales referenciados no existen.", file=sys.stderr)
            sys.exit(1)
        print("  Todos los ficheros referenciados existen.")
    # Rewrite all six path columns to their destination-relative form.
    for col in PATH_COLS:
        final[col] = final.apply(lambda row: build_output_path(row[col], row["experiment_id"], col), axis=1)
    # Write CSVs.
    out_cols = PATH_COLS + ["timestamp", "throttle", "steer", "brake", "speed", "experiment_id", "split", "maneuver", "maneuver_name"]
    internal = {"circuit", "_dataset_dir"}
    out_cols += [c for c in final.columns if c not in out_cols and c not in internal]
    for split in SPLITS:
        output_csv = args.out / f"{split}.csv"
        final.loc[final["split"] == split, out_cols].to_csv(output_csv, index=False)
        print(f"  Escrito: {output_csv}")
    total_all, total_labeled, total_kept = len(all_df), len(labeled), len(final)
    scarce = {}
    for s in ("valid", "test"):
        c = min(class_counts[s], key=class_counts[s].get)
        scarce[s] = f"clase mas escasa: {MANEUVER_NAMES[c]} ({class_counts[s][c]} fotogramas)"
    per_k = n_train / k
    binding = [s for s, v in limits.items() if v == k]
    avail = pd.DataFrame({"disponibles": {s: len(pools[s]) for s in SPLITS}, "conservados": {s: len(kept[s]) for s in SPLITS}})
    avail["descartados"] = avail["disponibles"] - avail["conservados"]
    avail["%conservado"] = (100 * avail["conservados"] / avail["disponibles"]).round(1)
    avail["%del_dataset"] = (100 * avail["conservados"] / total_kept).round(1)
    lines = [
        f"Umbral de steer: +-{args.steer_threshold}   |   semilla: {args.seed}",
        f"Circuitos por split: {SPLITS} (los dos sentidos de cada circuito, juntos)",
        f"Objetivo: train {TRAIN_PCT}% / valid {VAL_PCT}% / test {TEST_PCT}%; valid y test con 1/3 de cada clase",
        "", f"Fotogramas leidos: {total_all} | sin steer (descartados): {n_unknown} | con etiqueta: {total_labeled}",
        f"Se conservan {total_kept} ({100 * total_kept / total_labeled:.1f}% de los etiquetados); se descartan {total_labeled - total_kept}.", "",
        "== Que limita el tamano ==", f"  valid: {limits['valid']} por clase ({scarce['valid']})", f"  test : {limits['test']} por clase ({scarce['test']})",
        f"  train: caben {limits['train']} unidades k ({len(pools['train'])} fotogramas etiquetados / {per_k:g} por unidad)",
        f"  -> k = {k} (limita: {', '.join(binding)}): valid {3 * k}, test {3 * k}, train {n_train}", "",
        "== Disponible -> conservado ==", avail.loc[list(SPLITS)].to_string(), "", "== Resultado por split ==", distribution_table(final, ["split"]).loc[list(SPLITS)].to_string(), "",
        "== Por recorrido ==", distribution_table(final, ["split", "experiment_id"]).to_string(), ""
    ]
    summary = "\n".join(lines)
    (args.out / "summary.txt").write_text(summary + "\n")
    print("\n" + summary)
    print(f"\nEscrito en {args.out.resolve()}")


if __name__ == "__main__": main()