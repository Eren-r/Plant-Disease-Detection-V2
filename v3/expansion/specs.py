"""Explicit crop and organ registry for the V3 expansion.

Dataset labels are dataset classes, not expert-confirmed diagnoses.
Pomegranate is deliberately FRUIT-only; do not use for leaf screening.
"""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CropSpec:
    key: str
    name: str
    organ: str
    classes: tuple[str, ...]
    dataset: str
    doi: str

    @property
    def folder(self):
        return ROOT / "models" / self.key

    @property
    def checkpoint(self):
        return self.folder / f"efficientnet_b0_{self.key}_best.pth"


SPECS = {
    "Mango": CropSpec("mango", "Mango", "leaf", (
        "Mango_Anthracnose", "Mango_Bacterial_Canker", "Mango_Cutting_Weevil",
        "Mango_Die_Back", "Mango_Gall_Midge", "Mango_healthy",
        "Mango_Powdery_Mildew", "Mango_Sooty_Mould",
    ), "MLD24 v1", "10.17632/6dvpywm2m2.1"),
    "Papaya": CropSpec("papaya", "Papaya", "leaf", (
        "Papaya_Anthracnose", "Papaya_Bacterial_Spot", "Papaya_Curl",
        "Papaya_healthy", "Papaya_Mealybug", "Papaya_Mite_Disease",
        "Papaya_Mosaic", "Papaya_Ringspot",
    ), "Papaya Leaf Disease Image Dataset v1 (raw only)", "10.17632/3kwgxg4stb.1"),
    "Pomegranate (fruit)": CropSpec("pomegranate", "Pomegranate (fruit)", "fruit", (
        "Pomegranate_Alternaria", "Pomegranate_Anthracnose",
        "Pomegranate_Bacterial_Blight", "Pomegranate_Cercospora",
        "Pomegranate_healthy",
    ), "Pomegranate Fruit Diseases Dataset v1", "10.17632/b6s2rkpmvh.1"),
}
BY_KEY = {spec.key: spec for spec in SPECS.values()}
