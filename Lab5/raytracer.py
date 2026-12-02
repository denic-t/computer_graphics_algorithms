"""Обратная трассировка лучей с локальным освещением: камера, пересечения, источники, затенение."""
from dataclasses import dataclass

import numpy as np


def norm(v):
    """Нормирует вектора по последней оси."""
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


@dataclass
class Material:
    """Коэффициенты диффузного Kd и зеркального Ks отражения RGB, показатель блика p."""
    kd: tuple
    ks: tuple
    shininess: float


@dataclass
class PointLight:
    """Точечный источник с диаграммой Ламберта: позиция, ось, сила света I0 RGB, Вт/ср."""
    position: tuple
    axis: tuple
    intensity: tuple

    def illuminance(self, points, normals):
        """Освещённость E в точках x с нормалями n, направление на источник s и расстояние r."""
        l = np.asarray(self.position, float) - points
        r = np.linalg.norm(l, axis=1)
        s = l / r[:, None]
        a = norm(np.asarray(self.axis, float))
        cos_theta_x = np.sum(normals * s, axis=1)
        cos_theta_l = -s @ a
        # 3275, (5.10): E = I0 cos_theta_l cos_theta_x / r^2
        E = np.asarray(self.intensity, float) * (cos_theta_l * cos_theta_x / r ** 2)[:, None]
        E[(cos_theta_x <= 0) | (cos_theta_l <= 0)] = 0
        return E, s, r


@dataclass
class DirectionalLight:
    """Параллельный источник: направление распространения, освещённость E0 RGB, Вт/м²."""
    direction: tuple
    irradiance: tuple

    def illuminance(self, points, normals):
        """Освещённость E в точках x с нормалями n, направление на источник s и расстояние inf."""
        s = -norm(np.asarray(self.direction, float))
        # 3275, (5.12): E = E0 max(0, n·s)
        E = np.asarray(self.irradiance, float) * np.maximum(0, normals @ s)[:, None]
        return E, np.tile(s, (len(points), 1)), np.full(len(points), np.inf)


@dataclass
class Camera:
    """Камера-обскура: позиция, точка взгляда, вертикальный угол обзора, размер в пикселях, n антиалиасинга."""
    position: tuple
    look_at: tuple
    fov_deg: float
    width: int
    height: int
    aa: int

    def generate_rays(self):
        """Первичные лучи через все пиксели и подвыборки n×n в порядке i, j, a, b."""
        W, H, n = self.width, self.height, self.aa
        pos = np.asarray(self.position, float)
        f = norm(np.asarray(self.look_at, float) - pos)
        X = norm(np.cross(f, [0.0, 0.0, 1.0]))
        Y = np.cross(X, f)
        h = np.tan(np.radians(self.fov_deg) / 2)
        aspect = W / H
        i, j, a, b = np.meshgrid(np.arange(H), np.arange(W), np.arange(n), np.arange(n), indexing="ij")
        u = ((j + (b + 0.5) / n) / W).reshape(-1, 1)
        v = ((i + (a + 0.5) / n) / H).reshape(-1, 1)
        # lecture 11, slide 33: pinhole camera ray
        dirs = norm(f + (2 * u - 1) * h * aspect * X + (1 - 2 * v) * h * Y)
        return np.tile(pos, (len(dirs), 1)), dirs


@dataclass
class Scene:
    """Сцена: треугольники (T, 3, 3), номер материала каждого треугольника, материалы, источники."""
    triangles: np.ndarray
    material_ids: list
    materials: list
    lights: list


def intersect(triangles, origins, dirs, t_max):
    """Ближайшее пересечение каждого луча с треугольниками: t и номер треугольника, при промахе inf и -1."""
    t_best = np.full(len(origins), np.inf)
    index = np.full(len(origins), -1)
    for k, (A, B, C) in enumerate(np.asarray(triangles, float)):
        # lecture 11, slide 36: ray-plane intersection
        N = np.cross(B - A, C - A)
        n = N / np.linalg.norm(N)
        dn = dirs @ n
        dn = np.where(np.abs(dn) < 1e-12, np.nan, dn)
        t = ((A - origins) @ n) / dn
        P = origins + t[:, None] * dirs
        # lecture 11, slide 37: barycentric test
        lambda_a = np.cross(B - P, C - P) @ n / np.linalg.norm(N)
        lambda_b = np.cross(C - P, A - P) @ n / np.linalg.norm(N)
        lambda_c = 1 - lambda_a - lambda_b
        hit = ((t > 1e-6) & (t < t_max) & (t < t_best)
               & (lambda_a >= -1e-9) & (lambda_b >= -1e-9) & (lambda_c >= -1e-9))
        t_best[hit] = t[hit]
        index[hit] = k
    return t_best, index


def shade(scene, x, n, d, material_ids):
    """Яркость L в точках x: теневые лучи к источникам, Ламберт и Блинн-Фонг."""
    Kd = np.array([m.kd for m in scene.materials], float)[material_ids]
    Ks = np.array([m.ks for m in scene.materials], float)[material_ids]
    p = np.array([m.shininess for m in scene.materials], float)[material_ids][:, None]
    v = -d
    L = np.zeros_like(x)
    for light in scene.lights:
        E, s, dist = light.illuminance(x, n)
        # lecture 11, slide 39: shadow ray starts at x + eps n
        t, _ = intersect(scene.triangles, x + 1e-4 * n, s, dist)
        V = np.isinf(t)[:, None]
        h = norm(s + v)
        # 3281, (3.4.5.1) and (3.4.5.3): Lambert Kd/pi + Blinn-Phong Ks (n·h)^p
        L += V * E * (Kd / np.pi + Ks * np.maximum(0, np.sum(n * h, axis=1))[:, None] ** p)
    return L


def render(scene, camera):
    """Абсолютные яркости пикселей (H, W, 3): среднее по подвыборкам n×n."""
    origins, dirs = camera.generate_rays()
    t, index = intersect(scene.triangles, origins, dirs, np.inf)
    hit = index >= 0
    d = dirs[hit]
    x = origins[hit] + t[hit, None] * d
    A, B, C = np.asarray(scene.triangles, float)[index[hit]].transpose(1, 0, 2)
    n = norm(np.cross(B - A, C - A))
    n[np.sum(n * d, axis=1) > 0] *= -1
    L = np.zeros_like(dirs)
    L[hit] = shade(scene, x, n, d, np.asarray(scene.material_ids)[index[hit]])
    return L.reshape(camera.height, camera.width, camera.aa ** 2, 3).mean(axis=2)


def to_display(radiance, mode="mean", gamma=2.2):
    """Перевод абсолютных яркостей в 0-255: нормировка, отсечение > 1, гамма-коррекция."""
    numerator, denominator = (0.5, radiance.mean()) if mode == "mean" else (1.0, radiance.max())
    k = numerator / denominator if denominator > 0 else 0.0
    # lecture 5, slide 12: gamma correction V^(1/gamma)
    V = np.minimum(k * radiance, 1) ** (1 / gamma)
    return np.round(255 * V).astype(np.uint8)


def save_ppm(path, image):
    """Сохраняет изображение uint8 (H, W, 3) в файл PPM P6."""
    with open(path, "wb") as file:
        file.write(f"P6\n{image.shape[1]} {image.shape[0]}\n255\n".encode())
        file.write(image.tobytes())
