import math


class Vector:
    def __init__(self, *components):
        if len(components) == 1 and isinstance(components[0], (list, tuple)):
            components = tuple(components[0])
        self._data = tuple(float(c) for c in components)

    @property
    def dim(self):
        return len(self._data)

    @property
    def data(self):
        return self._data

    def __len__(self):
        return self.dim

    def __getitem__(self, i):
        return self._data[i]

    def __iter__(self):
        return iter(self._data)

    def __repr__(self):
        return f"Vector({', '.join(map(str, self._data))})"

    def __add__(self, other):
        if not isinstance(other, Vector) or self.dim != other.dim:
            raise ValueError("Размерности не совпадают")
        return Vector(*(a + b for a, b in zip(self, other)))

    def __sub__(self, other):
        if not isinstance(other, Vector) or self.dim != other.dim:
            raise ValueError("Размерности не совпадают")
        return Vector(*(a - b for a, b in zip(self, other)))

    def __mul__(self, scalar):
        if isinstance(scalar, (int, float)):
            return Vector(*(a * scalar for a in self))
        if isinstance(scalar, Vector):
            return self.dot(scalar)
        raise TypeError

    __rmul__ = __mul__

    def __truediv__(self, scalar):
        if scalar == 0:
            raise ZeroDivisionError
        return self * (1.0 / scalar)

    def __neg__(self):
        return self * -1

    def __eq__(self, other):
        if not isinstance(other, Vector) or self.dim != other.dim:
            return False
        return all(abs(a - b) < 1e-12 for a, b in zip(self, other))

    def dot(self, other):
        if self.dim != other.dim:
            raise ValueError("Размерности не совпадают")
        return sum(a * b for a, b in zip(self, other))

    def norm(self, p=2):
        if p == float("inf"):
            return max(abs(x) for x in self)
        return sum(abs(x) ** p for x in self) ** (1.0 / p)

    def normalized(self):
        n = self.norm()
        if n == 0:
            raise ValueError("Нулевой вектор не нормируется")
        return self / n

    def distance(self, other):
        return (self - other).norm()

    def angle(self, other):
        denom = self.norm() * other.norm()
        if denom == 0:
            raise ValueError("Нулевой вектор")
        cos = max(-1.0, min(1.0, self.dot(other) / denom))
        return math.acos(cos)

    def cross(self, other):
        if self.dim != 3 or other.dim != 3:
            raise ValueError("Векторное произведение только для 3D")
        a, b, c = self
        d, e, f = other
        return Vector(b * f - c * e, c * d - a * f, a * e - b * d)

    def project(self, other):
        n2 = other.dot(other)
        if n2 == 0:
            raise ValueError("Нулевой вектор")
        return other * (self.dot(other) / n2)

    def is_orthogonal(self, other, tol=1e-9):
        return abs(self.dot(other)) < tol

    @staticmethod
    def zero(n):
        return Vector(*([0.0] * n))

    @staticmethod
    def basis(n, i):
        v = [0.0] * n
        v[i] = 1.0
        return Vector(*v)