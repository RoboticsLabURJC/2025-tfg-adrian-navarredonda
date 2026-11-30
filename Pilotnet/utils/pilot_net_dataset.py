
from torch.utils.data import Dataset
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torchvision import transforms
import numpy as np
import os
import csv


class PilotNetDataset(Dataset):
    def __init__(self, folder_paths, mirrored=False, transform=None, preprocessing=None, image_column="mask_path"):
        self.image_paths, self.labels = [], []
        self.transform = transform
        self.mirrored = mirrored
        self.preprocessing = preprocessing
        self.image_column = image_column
        self.image_shape = (66, 200, 2) # tamano de imagen por 2 canales (2 por que es one hot encoding)

        for folder in folder_paths:
            csv_path = os.path.join(folder, "dataset.csv")
            if not os.path.exists(csv_path):
                print(f"[Warning] No se encontró: {csv_path}")
                continue

            with open(csv_path, "r") as f:
                for row in csv.DictReader(f):
                    if image_column not in row:
                        raise ValueError(f"La columna '{image_column}' no existe en {csv_path}")

                    img_rel = row[image_column].lstrip("/")
                    img_abs = os.path.join(folder, img_rel)

                    if not os.path.isfile(img_abs):
                        print(f"[Warning] Falta archivo: {img_abs}")
                        continue

                    steer = float(row["steer"])
                    throttle = float(row["throttle"])

                    self.image_paths.append(img_abs)
                    self.labels.append([steer, throttle])

                    if self.mirrored:
                        self.image_paths.append((img_abs, "mirror"))
                        self.labels.append([-steer, throttle])

        self.num_labels = 2
        self.is_npy = image_column in ("cones_ohe", "bb_box_ohe", "spline_ohe")

        if self.transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((66, 200)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3)
            ])

        print(f"[Dataset] Columna de entrada: {self.image_column}")
        print(f"[Dataset] Tipo de carga: {'NumPy (.npy)' if self.is_npy else 'Imagen (PIL)'}")
        print(f"[Dataset] Archivos cargados: {len(self.image_paths)}")

    def __len__(self):
        return len(self.image_paths)

    def load_npy(self, img_path, mirrored):
        array = np.load(img_path)

        if array.ndim == 2:
            tensor = torch.from_numpy(array).unsqueeze(0)
        elif array.ndim == 3:
            # Convert HWC to CHW when necessary.
            if array.shape[0] <= 16 and array.shape[-1] > 16:
                tensor = torch.from_numpy(array)
            else:
                tensor = torch.from_numpy(array).permute(2, 0, 1)
        else:
            raise ValueError(f"Dimensiones no soportadas en {img_path}: {array.shape}")

        tensor = tensor.float()

        if mirrored:
            tensor = torch.flip(tensor, dims=[-1])

        # Resize OHE arrays without interpolating between classes.
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(66, 200),
            mode="nearest"
        ).squeeze(0)

        return tensor

    def __getitem__(self, idx):
        entry = self.image_paths[idx]
        mirrored = isinstance(entry, tuple) and entry[1] == "mirror"
        img_path = entry[0] if isinstance(entry, tuple) else entry

        if self.is_npy:
            img = self.load_npy(img_path, mirrored)
        else:
            img = Image.open(img_path).convert("RGB")

            if mirrored:
                img = ImageOps.mirror(img)

            img = self.transform(img)

        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return img, y
