"""Сцена по умолчанию: комната без потолка и передней стены, куб, пирамида, два источника, камера.

Оси: X вправо, Y вперёд от наблюдателя вглубь комнаты, Z вверх. Пол z = 0, комната x от 0 до 6, y от 0 до 7.
"""
import numpy as np

from raytracer import Camera, DirectionalLight, Material, PointLight, Scene

LIGHT_TARGET = (3.0, 4.0, 0.0)


def quad(a, b, c, d):
    """Делит четырёхугольник abcd на два треугольника."""
    return [(a, b, c), (a, c, d)]


def build_scene():
    """Сцена по умолчанию: 26 треугольников, 4 материала, 2 источника."""
    floor = quad((0, 0, 0), (6, 0, 0), (6, 7, 0), (0, 7, 0))
    walls = (quad((0, 7, 0), (6, 7, 0), (6, 7, 2.5), (0, 7, 2.5))
             + quad((0, 0, 0), (0, 7, 0), (0, 7, 2.5), (0, 0, 2.5))
             + quad((6, 0, 0), (6, 7, 0), (6, 7, 2.5), (6, 0, 2.5)))

    x0, x1, y0, y1, z0, z1 = 0.9, 2.3, 3.3, 4.7, 0.0, 1.4
    cube = (quad((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))
            + quad((x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1))
            + quad((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0))
            + quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))
            + quad((x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1))
            + quad((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)))

    base = [(3.5, 3.9, 0), (5.1, 3.9, 0), (5.1, 5.5, 0), (3.5, 5.5, 0)]
    apex = (4.3, 4.7, 1.8)
    pyramid = [(base[k], base[(k + 1) % 4], apex) for k in range(4)] + quad(*base)

    materials = [
        Material(kd=(0.7, 0.7, 0.7), ks=(0.0, 0.0, 0.0), shininess=1),
        Material(kd=(0.7, 0.15, 0.1), ks=(0.3, 0.3, 0.3), shininess=40),
        Material(kd=(0.15, 0.3, 0.7), ks=(0.3, 0.3, 0.3), shininess=20),
        Material(kd=(0.8, 0.8, 0.8), ks=(0.0, 0.0, 0.0), shininess=1),
    ]
    light_position = (0.5, 0.0, 2.5)
    lights = [
        PointLight(position=light_position, axis=tuple(np.subtract(LIGHT_TARGET, light_position)),
                   intensity=(60.0, 51.0, 42.0)),
        DirectionalLight(direction=(1.0, 1.0, -2.0), irradiance=(0.3, 0.4, 0.6)),
    ]
    return Scene(triangles=np.array(floor + cube + pyramid + walls, float),
                 material_ids=[0] * len(floor) + [1] * len(cube) + [2] * len(pyramid) + [3] * len(walls),
                 materials=materials, lights=lights)


def default_camera():
    """Камера по умолчанию: (3, -3, 3.5) смотрит в (3, 4, 0.6), угол 40°, 500×500, n = 2."""
    return Camera(position=(3.0, -3.0, 3.5), look_at=(3.0, 4.0, 0.6), fov_deg=40, width=500, height=500, aa=2)
