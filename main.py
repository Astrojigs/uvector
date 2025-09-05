from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Union

import numpy as np
import astropy.units as u
from astropy.units import Quantity

NumberLike = Union[int, float]
ScalarLike = Union[NumberLike, Quantity]


def _to_quantity(x: ScalarLike) -> Quantity:
    return x if isinstance(x, Quantity) else Quantity(x, u.one)


def _zero_like_unit(unit: u.UnitBase) -> Quantity:
    return 0 * unit


@dataclass
class Vector:
    """
    A units-aware 3D vector built on astropy.units.Quantity.

    - All components must be *equivalent* units (e.g., m and cm allowed).
    - 2D vectors are represented with z == 0 * unit.
    """
    x: Quantity
    y: Quantity
    z: Quantity

    __slots__ = ("x", "y", "z")

    # ---------- Constructors ----------

    def __init__(self, *args: ScalarLike, z: ScalarLike | None = None):
        """
        Usage:
          Vector(x, y)               -> 2D, z = 0*unit
          Vector(x, y, z)            -> 3D
          Vector([x, y])             -> 2D
          Vector([x, y, z])          -> 3D
          Vector(np.array([...]))    -> 2D/3D
        """
        if len(args) == 1 and hasattr(args[0], "__iter__"):
            coords = list(args[0])  # type: ignore[arg-type]
            if len(coords) not in (2, 3):
                raise ValueError("Sequence must have length 2 or 3")
            x, y = coords[0], coords[1]
            z_in = coords[2] if len(coords) == 3 else None
        elif len(args) in (2, 3):
            x, y = args[0], args[1]
            z_in = args[2] if len(args) == 3 else None
        else:
            raise TypeError(
                "Invalid arguments. Use (x,y), (x,y,z), or a length-2/3 iterable."
            )

        qx, qy = _to_quantity(x), _to_quantity(y)
        if z is not None and z_in is not None:
            raise TypeError("Provide either kwarg z or a 3rd positional component, not both.")
        qz = _to_quantity(z if z is not None else (z_in if z_in is not None else 0))

        # For 2D, ensure z carries a unit consistent with x/y
        unit = _common_unit(qx, qy, qz)
        if qz.to_value(unit) == 0:
            qz = _zero_like_unit(unit)

        self.x, self.y, self.z = qx.to(unit), qy.to(unit), qz.to(unit)

    @classmethod
    def from_polar(cls, r: ScalarLike, theta: Quantity) -> "Vector":
        """
        2D polar -> Vector. theta is an angle Quantity (deg or rad).
        """
        qr = _to_quantity(r)
        ang = theta.to(u.rad).value
        return cls(qr * np.cos(ang), qr * np.sin(ang), _zero_like_unit(qr.unit))

    @classmethod
    def from_spherical(
            cls,
            r: ScalarLike,
            theta: Quantity,
            phi: Quantity,
            convention: str = "physics",
    ) -> "Vector":
        """
        3D spherical -> Vector.

        conventions:
          - 'physics' (default): theta = polar angle from +z, phi = azimuth from +x in xy-plane.
          - 'math':     same as physics (common in math texts).
        """
        qr = _to_quantity(r)
        th = theta.to(u.rad).value
        ph = phi.to(u.rad).value
        # physics/mathematical convention
        x = qr * np.sin(th) * np.cos(ph)
        y = qr * np.sin(th) * np.sin(ph)
        z = qr * np.cos(th)
        return cls(x, y, z)

    # ---------- Properties & helpers ----------

    @property
    def unit(self) -> u.UnitBase:
        """The (common) unit of components."""
        return self.x.unit

    @property
    def xyz(self) -> Tuple[Quantity, Quantity, Quantity]:
        return self.x, self.y, self.z

    @property
    def xy(self) -> Tuple[Quantity, Quantity]:
        return self.x, self.y

    def as_quantity_array(self) -> Quantity:
        """Return a length-3 Quantity array [x, y, z] with units."""
        return Quantity([self.x.value, self.y.value, self.z.value], self.unit)

    def to_cartesian_representation(self):
        """Convert to astropy CartesianRepresentation."""
        from astropy.coordinates import CartesianRepresentation
        return CartesianRepresentation(self.x, self.y, self.z)

    def to(self, unit: u.UnitBase) -> "Vector":
        """Convert all components to the specified unit (assign if dimensionless)."""

        def convert(q: Quantity) -> Quantity:
            return q if not q.unit.is_unity() else q.value * unit

        return Vector(self.x.to(unit) if not self.x.unit.is_unity() else convert(self.x),
                      self.y.to(unit) if not self.y.unit.is_unity() else convert(self.y),
                      self.z.to(unit) if not self.z.unit.is_unity() else convert(self.z))

    def to_polar(self) -> Tuple[Quantity, Quantity]:
        """Return (r, theta) with theta in radians."""
        r = self.magnitude
        theta = np.arctan2(self.y.to_value(self.unit), self.x.to_value(self.unit)) * u.rad
        return r, theta

    def to_spherical(self, convention: str = "physics") -> Tuple[Quantity, Quantity, Quantity]:
        """Return (r, theta, phi) with angles in radians (physics convention)."""
        r = self.magnitude
        x, y, z = (c.to_value(self.unit) for c in self.xyz)
        if r.value == 0:
            return r, 0.0 * u.rad, 0.0 * u.rad
        theta = np.arccos(np.clip(z / r.to_value(self.unit), -1.0, 1.0)) * u.rad
        phi = np.arctan2(y, x) * u.rad
        return r, theta, phi

    @property
    def magnitude(self) -> Quantity:
        return np.sqrt(self.x ** 2 + self.y ** 2 + self.z ** 2)

    @property
    def unit_vector(self) -> "Vector":
        return self.normalize()

    def normalize(self) -> "Vector":
        mag = self.magnitude
        if np.isclose(mag.to_value(self.unit), 0.0):
            raise ValueError("Cannot normalize a zero vector.")
        return self * (1 / mag)

    def is_zero(self, atol: float = 0.0) -> bool:
        return np.allclose(self.as_quantity_array().to_value(self.unit), 0.0, atol=atol)

    def distance_to(self, other: "Vector") -> Quantity:
        other = other.to(self.unit)
        d = Vector(self.x - other.x, self.y - other.y, self.z - other.z)
        return d.magnitude

    # ---------- Operators ----------

    def __len__(self) -> int:
        return 3

    def __iter__(self):
        return iter([self.x, self.y, self.z])

    def __getitem__(self, idx: int) -> Quantity:
        return (self.x, self.y, self.z)[idx]

    def _coerce_other(self, other: "Vector") -> "Vector":
        if not isinstance(other, Vector):
            raise TypeError(f"Expected Vector, got {type(other).__name__}")
        return other.to(self.unit)

    def __add__(self, other: "Vector") -> "Vector":
        other = self._coerce_other(other)
        return Vector(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: "Vector") -> "Vector":
        other = self._coerce_other(other)
        return Vector(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scalar: ScalarLike) -> "Vector":
        q = _to_quantity(scalar)
        return Vector(self.x * q, self.y * q, self.z * q)

    def __rmul__(self, scalar: ScalarLike) -> "Vector":
        return self.__mul__(scalar)

    def __truediv__(self, scalar: ScalarLike) -> "Vector":
        q = _to_quantity(scalar)
        return Vector(self.x / q, self.y / q, self.z / q)

    def __floordiv__(self, scalar: ScalarLike) -> "Vector":
        q = _to_quantity(scalar)
        return Vector(self.x // q, self.y // q, self.z // q)

    def __neg__(self) -> "Vector":
        return Vector(-self.x, -self.y, -self.z)

    def __pos__(self) -> "Vector":
        return self

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Vector):
            return False
        other = other.to(self.unit)
        return np.allclose(
            [self.x.value, self.y.value, self.z.value],
            [other.x.value, other.y.value, other.z.value],
            atol=1e-9
        )

    # ---------- Vector ops ----------

    def dot(self, other: "Vector") -> Quantity:
        other = other.to(self.unit)
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: "Vector") -> "Vector":
        other = other.to(self.unit)
        return Vector(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def project_onto(self, other: "Vector") -> "Vector":
        if other.is_zero():
            raise ValueError("Cannot project onto a zero vector.")
        other = other.to(self.unit)
        scalar = self.dot(other) / (other.magnitude ** 2)  # dimensionless
        return Vector(scalar * other.x, scalar * other.y, scalar * other.z)

    def angle(self, other: "Vector") -> Quantity:
        if self.is_zero() or other.is_zero():
            raise ValueError("Cannot compute angle with a zero vector.")
        other = other.to(self.unit)
        cos_theta = (self.dot(other) / (self.magnitude * other.magnitude)).to_value(u.one)
        cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
        return np.degrees(np.arccos(cos_theta)) * u.deg

    # ---------- Conversions & display ----------

    def value(self) -> "Vector":
        """Return a dimensionless copy (drops units)."""
        return Vector(self.x.value, self.y.value, self.z.value)

    def tolist(self) -> list[float]:
        return [self.x.value, self.y.value, self.z.value]

    def _latex_str(self, fmt: str = ".2f") -> str:
        def part(q: Quantity) -> str:
            val = f"{q.value:{fmt}}"
            unit = "" if q.unit.is_unity() else f"\\,\\mathrm{{{q.unit}}}"
            return f"{val}{unit}"

        return rf"\langle {part(self.x)}, {part(self.y)}, {part(self.z)} \rangle"

    def __repr__(self) -> str:
        return f"Vector(x={self.x}, y={self.y}, z={self.z})"

    def __str__(self) -> str:
        def part(q: Quantity) -> str:
            return f"{q.value:.2f}{'' if q.unit.is_unity() else f' {q.unit}'}"

        return f"Vector({part(self.x)}, {part(self.y)}, {part(self.z)})"

    def _repr_latex_(self) -> str:
        return rf"${self._latex_str()}$"


def _common_unit(*qs: Quantity) -> u.UnitBase:
    """
    Find a common equivalent unit across components (defaults to the first’s unit).
    Raises if any pair is not convertible.
    """
    # pick first non-dimensionless unit as the "anchor" if present
    anchor = next((q.unit for q in qs if not q.unit.is_unity()), qs[0].unit)
    # validate convertibility
    for q in qs:
        # Raises UnitConversionError if not convertible
        _ = q.to(anchor) if not q.unit.is_unity() else q.value * anchor
    return anchor
