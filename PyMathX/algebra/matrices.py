from .vectors import Vector


class Matrix:
    def __init__(self, rows):
        rows = [list(map(float, row)) for row in rows]
        if not rows:
            raise ValueError("Пустая матрица")
        n = len(rows[0])
        if any(len(row) != n for row in rows):
            raise ValueError("Строки разной длины")
        self._rows = rows

    @property
    def shape(self):
        return (len(self._rows), len(self._rows[0]))

    @property
    def nrows(self):
        return self.shape[0]

    @property
    def ncols(self):
        return self.shape[1]

    def __getitem__(self, i):
        return self._rows[i]

    def __repr__(self):
        return f"Matrix({self._rows})"

    def __add__(self, other):
        if self.shape != other.shape:
            raise ValueError("Формы не совпадают")
        return Matrix([
            [a + b for a, b in zip(r1, r2)]
            for r1, r2 in zip(self._rows, other._rows)
        ])

    def __sub__(self, other):
        if self.shape != other.shape:
            raise ValueError("Формы не совпадают")
        return Matrix([
            [a - b for a, b in zip(r1, r2)]
            for r1, r2 in zip(self._rows, other._rows)
        ])

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return Matrix([[c * other for c in row] for row in self._rows])
        if isinstance(other, Matrix):
            return self.matmul(other)
        if isinstance(other, Vector):
            return self.matvec(other)
        raise TypeError

    __rmul__ = __mul__

    def matmul(self, other):
        if self.ncols != other.nrows:
            raise ValueError("Несовместимые размеры")
        result = []
        for i in range(self.nrows):
            row = []
            for j in range(other.ncols):
                s = sum(self._rows[i][k] * other._rows[k][j]
                        for k in range(self.ncols))
                row.append(s)
            result.append(row)
        return Matrix(result)

    def matvec(self, v):
        if self.ncols != v.dim:
            raise ValueError("Несовместимые размеры")
        return Vector(*[
            sum(self._rows[i][j] * v[j] for j in range(self.ncols))
            for i in range(self.nrows)
        ])

    def transpose(self):
        return Matrix([
            [self._rows[i][j] for i in range(self.nrows)]
            for j in range(self.ncols)
        ])

    @property
    def T(self):
        return self.transpose()

    def trace(self):
        if self.nrows != self.ncols:
            raise ValueError("Только для квадратных")
        return sum(self._rows[i][i] for i in range(self.nrows))

    def determinant(self):
        n = self.nrows
        if n != self.ncols:
            raise ValueError("Только для квадратных")
        a = [row[:] for row in self._rows]
        det = 1.0
        for i in range(n):
            pivot = max(range(i, n), key=lambda r: abs(a[r][i]))
            if abs(a[pivot][i]) < 1e-15:
                return 0.0
            if pivot != i:
                a[i], a[pivot] = a[pivot], a[i]
                det = -det
            det *= a[i][i]
            for r in range(i + 1, n):
                factor = a[r][i] / a[i][i]
                for c in range(i, n):
                    a[r][c] -= factor * a[i][c]
        return det

    def inverse(self):
        n = self.nrows
        if n != self.ncols:
            raise ValueError("Только для квадратных")
        aug = [row[:] + [1.0 if i == j else 0.0 for j in range(n)]
               for i, row in enumerate(self._rows)]
        for i in range(n):
            pivot = max(range(i, n), key=lambda r: abs(aug[r][i]))
            if abs(aug[pivot][i]) < 1e-15:
                raise ValueError("Матрица вырождена")
            aug[i], aug[pivot] = aug[pivot], aug[i]
            div = aug[i][i]
            aug[i] = [x / div for x in aug[i]]
            for r in range(n):
                if r != i:
                    factor = aug[r][i]
                    aug[r] = [x - factor * y for x, y in zip(aug[r], aug[i])]
        return Matrix([row[n:] for row in aug])

    def identity(n):
        return Matrix([[1.0 if i == j else 0.0 for j in range(n)]
                       for i in range(n)])

    def zeros(n, m):
        return Matrix([[0.0] * m for _ in range(n)])

    def __pow__(self, power):
        if power < 0:
            return self.inverse() ** (-power)
        if power == 0:
            return Matrix.identity(self.nrows)
        result = Matrix.identity(self.nrows)
        base = self
        while power:
            if power & 1:
                result = result.matmul(base)
            base = base.matmul(base)
            power >>= 1
        return result