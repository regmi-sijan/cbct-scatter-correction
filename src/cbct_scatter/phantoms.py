"""Phantoms made of upright cylinders, with exact path lengths along each ray.

Axes follow RTK: the patient axis (rotation axis) is y. The axial slice is x-z.
"""
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Cylinder:
    material: str
    radius: float        # mm
    x: float = 0.0       # centre, mm
    z: float = 0.0
    half_length: float = 100.0
    inner_radius: float = 0.0  # more than 0 makes a tube; its hole holds the body material


@dataclass(frozen=True)
class Phantom:
    """A body cylinder with inserts. Inserts lie inside the body and do not overlap.

    A rod may lie in the hole of a tube.
    """
    body: Cylinder
    inserts: tuple = ()

    def materials(self):
        return sorted({self.body.material, *(c.material for c in self.inserts)})

    def path_lengths(self, source, direction):
        """Length (mm) of every ray in every material: {material: array}."""
        total = {m: 0.0 for m in self.materials()}
        total[self.body.material] = chord(self.body, source, direction)
        for insert in self.inserts:
            length = chord(insert, source, direction)
            total[insert.material] = total[insert.material] + length
            total[self.body.material] = total[self.body.material] - length  # the insert replaces body
        return total


def chord(c, source, direction):
    """Length of rays source + t * direction inside one finite cylinder.

    direction: unit vectors, shape (..., 3). The ray is inside the cylinder where it
    is inside the infinite tube (a quadratic in t) and between the two flat ends.
    """
    if c.inner_radius > 0:
        solid = replace(c, inner_radius=0.0)
        return chord(solid, source, direction) - chord(replace(solid, radius=c.inner_radius), source, direction)
    dx, dy, dz = direction[..., 0], direction[..., 1], direction[..., 2]
    sx, sz = source[0] - c.x, source[2] - c.z
    a = dx**2 + dz**2
    b = 2 * (sx * dx + sz * dz)
    k = sx**2 + sz**2 - c.radius**2
    disc = b**2 - 4 * a * k
    root = np.sqrt(np.maximum(disc, 0.0))
    enter, leave = (-b - root) / (2 * a), (-b + root) / (2 * a)
    dy = np.where(np.abs(dy) < 1e-12, 1e-12, dy)
    t1, t2 = (-c.half_length - source[1]) / dy, (c.half_length - source[1]) / dy
    enter, leave = np.maximum(enter, np.minimum(t1, t2)), np.minimum(leave, np.maximum(t1, t2))
    return np.where(disc > 0, np.maximum(leave - enter, 0.0), 0.0)


def water_cylinder(diameter=200.0, half_length=100.0):
    return Phantom(Cylinder("water", diameter / 2, half_length=half_length))


def insert_phantom(diameter=200.0, half_length=100.0, insert_radius=14.0, ring=60.0):
    """Water cylinder with bone, fat and lung rods, 120 degrees apart on one ring."""
    rods = []
    for material, angle in (("bone", 0.0), ("fat", 120.0), ("lung", 240.0)):
        a = np.radians(angle)
        rods.append(Cylinder(material, insert_radius, ring * np.cos(a), ring * np.sin(a), half_length))
    return Phantom(Cylinder("water", diameter / 2, half_length=half_length), tuple(rods))


def random_phantom(rng, diameter):
    """Water cylinder with 2 to 5 rods of random size and place. Rods do not touch.

    The first rod is bone, the hardest case. The others are bone, fat or lung at random.
    """
    count, rods = int(rng.integers(2, 6)), []
    while len(rods) < count:
        material = str(rng.choice(["bone", "fat", "lung"])) if rods else "bone"
        radius = float(rng.uniform(8.0, 20.0))
        r, a = (diameter / 2 - radius - 5.0) * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        x, z = float(r * np.cos(a)), float(r * np.sin(a))
        if all(np.hypot(x - q.x, z - q.z) > radius + q.radius + 3.0 for q in rods):
            rods.append(Cylinder(material, radius, x, z))
    return Phantom(Cylinder("water", diameter / 2), tuple(rods))


def phantom_set(seed=2026, smallest=160.0, largest=240.0):
    """24 made-up phantoms: {"train": 16, "validation": 3, "test": 5}. Always the same ones.

    Within each group the diameters are spread evenly over the range, with a random step.
    """
    rng, groups = np.random.default_rng(seed), {}
    for name, count in (("train", 16), ("validation", 3), ("test", 5)):
        step = (largest - smallest) / count
        groups[name] = [random_phantom(rng, smallest + step * (k + rng.uniform())) for k in range(count)]
    return groups


def extra_test_phantoms(seed=2027, count=5, smallest=160.0, largest=240.0):
    """5 more test phantoms from the same recipe, added in Stage 5. They change nothing in phantom_set()."""
    rng, step = np.random.default_rng(seed), (largest - smallest) / count
    return [random_phantom(rng, smallest + step * (k + rng.uniform())) for k in range(count)]


def unlike_phantoms():
    """5 phantoms for Stage 6. Each one breaks one habit of the training set, where the body is a
    centred water cylinder of 16 to 24 cm with solid rods of at most 4 cm."""
    c = Cylinder
    return {
        "small": Phantom(c("water", 60.0), (c("bone", 10.0, 30.0, 0.0), c("fat", 10.0, -30.0, 0.0))),
        "large": Phantom(c("water", 130.0), (c("bone", 16.0, 70.0, 0.0), c("fat", 16.0, -35.0, 60.0), c("lung", 16.0, -35.0, -60.0))),
        "shifted": Phantom(c("water", 90.0, 30.0, 0.0),
                           (c("bone", 14.0, 30.0, 50.0), c("fat", 14.0, -15.0, -25.0), c("lung", 14.0, 75.0, -25.0))),
        "skull": Phantom(c("water", 90.0), (c("bone", 84.0, inner_radius=78.0), c("fat", 14.0, 35.0, 0.0), c("lung", 14.0, -35.0, 0.0))),
        "chest": Phantom(c("water", 120.0), (c("lung", 42.0, 55.0, 0.0), c("lung", 42.0, -55.0, 0.0),
                                              c("bone", 15.0, 0.0, -80.0), c("fat", 12.0, 0.0, 80.0))),
    }
