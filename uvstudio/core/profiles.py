"""Unwrap-Profile: Objektkategorie -> Seam- und Entfaltungsparameter.

Die KI-Klassifikation liefert eine Objektklasse; jede Klasse ist einem Profil
zugeordnet, das steuert, wo Seams entstehen (Kantenwinkel, Chart-Gewichte von
xatlas) und welche Entfaltungsmethode in Blender verwendet wird.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field


@dataclass
class UnwrapProfile:
    key: str
    title: str
    description: str
    sharp_angle: float            # Kanten mit größerem Knickwinkel werden zu Seams
    # xatlas ChartOptions
    max_cost: float = 2.0
    normal_deviation_weight: float = 2.0
    roundness_weight: float = 0.01
    straightness_weight: float = 6.0
    normal_seam_weight: float = 4.0
    texture_seam_weight: float = 0.5
    max_iterations: int = 2
    # Packing
    rotate_to_axis: bool = True
    # Blender
    blender_method: str = "ANGLE_BASED"   # ANGLE_BASED | CONFORMAL | MINIMUM_STRETCH
    respect_poly_diagonals: bool = True    # Diagonalen von Quads nie als Seam

    def to_dict(self) -> dict:
        return asdict(self)


PROFILES: dict[str, UnwrapProfile] = {
    "organic": UnwrapProfile(
        key="organic", title="Organisch",
        description="Figuren, Tiere, Köpfe: wenige, lange Seams in verdeckten Bereichen, "
                    "große zusammenhängende Inseln, winkeltreue Entfaltung.",
        sharp_angle=80.0, max_cost=4.0, normal_deviation_weight=1.0,
        roundness_weight=0.05, straightness_weight=2.0, normal_seam_weight=1.0,
        max_iterations=4, rotate_to_axis=False, blender_method="MINIMUM_STRETCH"),
    "hard_surface": UnwrapProfile(
        key="hard_surface", title="Hard Surface",
        description="Fahrzeuge, Waffen, Maschinen, Elektronik: Seams entlang harter Kanten, "
                    "gerade Inselränder, achsparallele Ausrichtung.",
        sharp_angle=40.0, max_cost=2.0, normal_deviation_weight=3.0,
        roundness_weight=0.01, straightness_weight=8.0, normal_seam_weight=6.0,
        max_iterations=3, rotate_to_axis=True, blender_method="ANGLE_BASED"),
    "architectural": UnwrapProfile(
        key="architectural", title="Architektur / Möbel",
        description="Gebäude, Räume, Möbel: planare Flächen als eigene Inseln, rechtwinklige "
                    "Inseln für kachelbare Texturen.",
        sharp_angle=30.0, max_cost=1.5, normal_deviation_weight=4.0,
        roundness_weight=0.0, straightness_weight=10.0, normal_seam_weight=8.0,
        max_iterations=2, rotate_to_axis=True, blender_method="ANGLE_BASED"),
    "cylindrical": UnwrapProfile(
        key="cylindrical", title="Rotationskörper",
        description="Flaschen, Tassen, Fässer, Rohre: Mantel als Band mit einer Längsnaht, "
                    "Deckel separat.",
        sharp_angle=50.0, max_cost=3.0, normal_deviation_weight=1.5,
        roundness_weight=0.02, straightness_weight=8.0, normal_seam_weight=5.0,
        max_iterations=3, rotate_to_axis=True, blender_method="CONFORMAL"),
    "terrain": UnwrapProfile(
        key="terrain", title="Gelände / Fels",
        description="Felsen, Gelände, Klippen: möglichst wenige, sehr große Inseln, "
                    "Verzerrung wird gleichmäßig verteilt.",
        sharp_angle=89.0, max_cost=6.0, normal_deviation_weight=0.5,
        roundness_weight=0.1, straightness_weight=1.0, normal_seam_weight=0.5,
        max_iterations=4, rotate_to_axis=False, blender_method="MINIMUM_STRETCH"),
    "fabric": UnwrapProfile(
        key="fabric", title="Stoff / Kleidung",
        description="Kleidung, Kissen, Vorhänge: Seams wie Schnittmuster-Nähte, "
                    "flächentreue Entfaltung.",
        sharp_angle=75.0, max_cost=3.5, normal_deviation_weight=1.0,
        roundness_weight=0.05, straightness_weight=3.0, normal_seam_weight=2.0,
        max_iterations=4, rotate_to_axis=False, blender_method="MINIMUM_STRETCH"),
}

DEFAULT_PROFILE = "hard_surface"


@dataclass
class Category:
    key: str
    label_de: str
    prompts: list
    profile: str


def _c(key, label, profile, *names):
    prompts = list(names) if names else [key.replace("_", " ")]
    return Category(key, label, prompts, profile)


# Objektklassen für die Zero-Shot-Erkennung. Jede Klasse hat mehrere englische
# Prompt-Begriffe (CLIP ist englisch trainiert) und ein zugeordnetes Profil.
CATEGORIES: list[Category] = [
    _c("human_character", "Menschliche Figur", "organic", "human character", "person standing", "humanoid figure"),
    _c("head", "Kopf / Büste", "organic", "human head", "bust sculpture", "face"),
    _c("hand", "Hand", "organic", "human hand"),
    _c("animal", "Tier", "organic", "animal", "four-legged animal", "dog"),
    _c("bird", "Vogel", "organic", "bird"),
    _c("fish", "Fisch / Meerestier", "organic", "fish", "sea creature"),
    _c("creature", "Kreatur / Monster", "organic", "monster creature", "dragon"),
    _c("plant", "Pflanze / Baum", "organic", "tree", "plant", "flower"),
    _c("food", "Lebensmittel", "organic", "fruit", "food"),
    _c("car", "Auto", "hard_surface", "car", "sports car", "truck"),
    _c("aircraft", "Flugzeug / Raumschiff", "hard_surface", "airplane", "spaceship", "helicopter"),
    _c("boat", "Boot / Schiff", "hard_surface", "boat", "ship"),
    _c("bicycle", "Fahrrad / Motorrad", "hard_surface", "bicycle", "motorcycle"),
    _c("weapon", "Waffe", "hard_surface", "gun", "rifle", "sword"),
    _c("robot", "Roboter / Mech", "hard_surface", "robot", "mech"),
    _c("machine", "Maschine / Technik", "hard_surface", "machine", "engine", "mechanical part"),
    _c("electronics", "Elektronik", "hard_surface", "computer", "phone", "camera", "headphones"),
    _c("tool", "Werkzeug", "hard_surface", "hammer", "wrench", "tool"),
    _c("shoe", "Schuh", "fabric", "shoe", "sneaker", "boot"),
    _c("clothing", "Kleidung", "fabric", "shirt", "jacket", "dress", "pants"),
    _c("pillow", "Kissen / Polster", "fabric", "pillow", "cushion"),
    _c("building", "Gebäude", "architectural", "building", "house", "tower"),
    _c("room", "Raum / Innenraum", "architectural", "room interior", "wall and floor"),
    _c("stairs", "Treppe", "architectural", "staircase"),
    _c("chair", "Stuhl / Sofa", "architectural", "chair", "sofa", "armchair"),
    _c("table", "Tisch", "architectural", "table", "desk"),
    _c("cabinet", "Schrank / Regal", "architectural", "cabinet", "shelf", "drawer"),
    _c("bed", "Bett", "architectural", "bed"),
    _c("box", "Kiste / Würfel", "architectural", "box", "crate", "cube"),
    _c("door", "Tür / Fenster", "architectural", "door", "window"),
    _c("bottle", "Flasche", "cylindrical", "bottle"),
    _c("cup", "Tasse / Becher", "cylindrical", "cup", "mug"),
    _c("vase", "Vase / Topf", "cylindrical", "vase", "pot"),
    _c("barrel", "Fass / Dose", "cylindrical", "barrel", "can", "cylinder"),
    _c("pipe", "Rohr / Säule", "cylindrical", "pipe", "column", "pillar"),
    _c("lamp", "Lampe", "cylindrical", "lamp"),
    _c("rock", "Fels / Stein", "terrain", "rock", "stone", "boulder"),
    _c("terrain", "Gelände", "terrain", "terrain", "landscape", "mountain"),
    _c("sphere", "Kugel / Ball", "organic", "sphere", "ball"),
    _c("donut", "Torus / Ring", "organic", "torus", "donut", "ring"),
]

CATEGORY_BY_KEY = {c.key: c for c in CATEGORIES}

PROMPT_TEMPLATES = [
    "a 3D render of a {}.",
    "a gray untextured 3D model of a {}.",
    "a clay render of a {}.",
]
