import math


class Complex:
    def __init__(self, re=0.0, im=0.0):
        self.re = float(re)
        self.im = float(im)

    @classmethod
    def from_polar(cls, r, theta):
        return cls(r * math.cos(theta), r * math.sin(theta))

    def __repr__(self):
        sign = "+" if self.im >= 0 else "-"
        return f"{self.re} {sign} {abs(self.im)}i"

    def __add__(self, o): return Complex(self.re + o.re, self.im + o.im)
    def __sub__(self, o): return Complex(self.re - o.re, self.im - o.im)
    def __mul__(self, o):
        return Complex(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )

    def __truediv__(self, o):
        d = o.re * o.re + o.im * o.im
        if d == 0:
            raise ZeroDivisionError
        return Complex(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )

    def __neg__(self): return Complex(-self.re, -self.im)

    def __abs__(self): return math.hypot(self.re, self.im)

    def __eq__(self, o):
        return abs(self.re - o.re) < 1e-12 and abs(self.im - o.im) < 1e-12

    @property
    def arg(self):
        return math.atan2(self.im, self.re)

    def conjugate(self):
        return Complex(self.re, -self.im)

    def polar(self):
        return abs(self), self.arg

    def sqrt(self):
        r, phi = self.polar()
        return Complex.from_polar(math.sqrt(r), phi / 2)