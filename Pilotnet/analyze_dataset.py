#!/usr/bin/env python3
"""Analyze cone counts in mask_fs_path and throttle distributions from dataset CSV files."""
import argparse
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def resolve_path(value, csv_dir):
    if pd.isna(value) or not str(value).strip():
        return None
    raw = str(value).strip()
    path = Path(raw)
    if path.is_absolute() and path.is_file():
        return path
    if path.is_absolute():
        path = Path(raw.lstrip("/"))
    return (csv_dir / path).resolve()


def crop_roi(image, roi):
    if roi is None:
        return image
    x1, y1, x2, y2 = roi
    h, w = image.shape[:2]
    x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"ROI no válido para imagen {w}x{h}: {roi}")
    return image[y1:y2, x1:x2]


def count_blobs(mask_path, roi=None, min_area=8, threshold=10):
    image = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"No se puede leer la imagen: {mask_path}")
    image = crop_roi(image, roi)
    if image.ndim == 2:
        foreground = image > threshold
    else:
        foreground = np.any(image[..., :3] > threshold, axis=2)
    binary = foreground.astype(np.uint8)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    return int(np.count_nonzero(areas >= min_area))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", type=Path, help="CSV(s) del dataset")
    parser.add_argument("--max-images", type=int, default=5000, help="Máximo de imágenes a analizar en total (0 = todas)")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--min-area", type=int, default=8, help="Área mínima para considerar un blob como cono")
    parser.add_argument("--threshold", type=int, default=10, help="Umbral para separar píxeles de fondo oscuro")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"), help="ROI en píxeles; si se omite usa toda la mask_fs")
    parser.add_argument("--out", type=Path, default=Path("dataset_analysis"))
    args = parser.parse_args()

    frames = []
    for csv_path in args.csv:
        csv_path = csv_path.resolve()
        if not csv_path.is_file():
            raise FileNotFoundError(f"No existe el CSV: {csv_path}")
        df = pd.read_csv(csv_path)
        missing = [c for c in ("mask_fs_path", "throttle") if c not in df.columns]
        if missing:
            raise ValueError(f"{csv_path}: faltan columnas {missing}")
        df = df.copy()
        df["_csv_dir"] = str(csv_path.parent)
        df["_source_csv"] = csv_path.name
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    data["throttle"] = pd.to_numeric(data["throttle"], errors="coerce")
    valid_paths = data["mask_fs_path"].notna() & (data["mask_fs_path"].astype(str).str.strip() != "")
    candidates = data.loc[valid_paths].copy()
    if args.max_images > 0 and len(candidates) > args.max_images:
        candidates = candidates.sample(n=args.max_images, random_state=args.seed)

    counts, missing_files, unreadable_files = [], [], []
    for idx, row in candidates.iterrows():
        image_path = resolve_path(row["mask_fs_path"], Path(row["_csv_dir"]))
        if image_path is None or not image_path.is_file():
            missing_files.append(str(image_path or row["mask_fs_path"]))
            continue
        try:
            n_cones = count_blobs(image_path, args.roi, args.min_area, args.threshold)
            counts.append({"row_index": idx, "source_csv": row["_source_csv"], "mask_fs_path": str(image_path), "cone_count": n_cones})
        except Exception as exc:
            unreadable_files.append((str(image_path), str(exc)))

    args.out.mkdir(parents=True, exist_ok=True)
    counts_df = pd.DataFrame(counts)
    counts_df.to_csv(args.out / "cone_counts.csv", index=False)

    if not counts_df.empty:
        values = counts_df["cone_count"].to_numpy()
        bins = np.arange(values.min() - 0.5, values.max() + 1.5, 1)
        plt.figure(figsize=(10, 5))
        plt.hist(values, bins=bins, edgecolor="black")
        plt.xticks(np.arange(values.min(), values.max() + 1, 1))
        plt.xlabel("Número de conos detectados en el ROI")
        plt.ylabel("Número de imágenes")
        plt.title(f"Distribución del número de conos (n={len(values)})")
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(args.out / "histogram_cone_count.png", dpi=160)
        plt.close()

    throttle = data["throttle"].dropna().to_numpy()
    if throttle.size:
        plt.figure(figsize=(10, 5))
        plt.hist(throttle, bins=50, edgecolor="black")
        plt.xlabel("Throttle")
        plt.ylabel("Número de muestras")
        plt.title(f"Distribución de throttle (n={len(throttle)})")
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(args.out / "histogram_throttle.png", dpi=160)
        plt.close()

    print("\n===== RESUMEN =====")
    print(f"CSV leídos: {len(args.csv)} | filas totales: {len(data)}")
    print(f"Imágenes seleccionadas: {len(candidates)} | contadas: {len(counts_df)}")
    print(f"Rutas inexistentes: {len(missing_files)} | imágenes no legibles: {len(unreadable_files)}")
    if not counts_df.empty:
        print("\nDistribución de conos:")
        print(counts_df["cone_count"].value_counts().sort_index().to_string())
        print(f"Media: {counts_df['cone_count'].mean():.2f} | mediana: {counts_df['cone_count'].median():.2f}")
    if throttle.size:
        print(f"\nThrottle: min={throttle.min():.4f}, max={throttle.max():.4f}, media={throttle.mean():.4f}, mediana={np.median(throttle):.4f}")
    if missing_files:
        print("\nPrimeras rutas inexistentes:")
        for p in missing_files[:10]:
            print("  " + p)
    if unreadable_files:
        print("\nPrimeros errores:")
        for p, e in unreadable_files[:10]:
            print(f"  {p}: {e}")
    print(f"\nResultados guardados en: {args.out.resolve()}")


if __name__ == "__main__":
    main()
