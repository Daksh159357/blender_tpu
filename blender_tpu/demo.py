import numpy as np
from .scene_compiler.scene_pack import Mesh, Instances, Camera, ScenePack, LIGHT_COLS, LIGHT_AREA


def sphere(n=24, m=48, radius=1.0, material=0):
    th, ph = np.meshgrid(np.linspace(0, np.pi, n + 1), np.linspace(0, 2 * np.pi, m + 1), indexing="ij")
    v = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
    tris = []
    for i in range(n):
        for j in range(m):
            a = i * (m + 1) + j; b = a + m + 1
            if i > 0: tris.append((a, b, a + 1))
            if i < n - 1: tris.append((a + 1, b, b + 1))
    t = np.array(tris, np.int32)
    v = v.astype(np.float32)
    return Mesh("sphere", v * radius, t, v[t], np.zeros((len(t), 3, 2), np.float32),
                np.full(len(t), material, np.int32))


def quad(half=4.0, material=0):
    v = np.array([[-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0]], np.float32)
    t = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    return Mesh("quad", v, t, np.tile(np.float32([0, 0, 1]), (2, 3, 1)),
                np.zeros((2, 3, 2), np.float32), np.full(2, material, np.int32))


def translate(x, y, z):
    m = np.eye(4); m[:3, 3] = x, y, z
    return m


def camera(distance=6.0, height=1.0, tan=0.45):
    # at -Y looking +Y, Z up
    m = np.array([[1, 0, 0, 0], [0, 0, -1, -distance], [0, 1, 0, height], [0, 0, 0, 1]], np.float32)
    return Camera(m, tan, tan)


def demo_scene():
    mats = np.array([[.7, .7, .7, 0, .8, 0, 0, 0, .04, -1], [.8, .2, .15, 0, .4, 0, 0, 0, .04, -1],
                     [.9, .7, .3, 1, .25, 0, 0, 0, .04, -1]], np.float32)
    meshes = [quad(material=0), sphere(material=1), sphere(material=2)]
    inst = Instances.create([0, 1, 2], [np.eye(4), translate(-1.1, 0, 1), translate(1.1, 0, 1)])
    light = np.zeros((1, LIGHT_COLS), np.float32)
    light[0, :10] = [LIGHT_AREA, 2, -2, 5, 0, 0, -1, 300, 290, 270]
    light[0, 10], light[0, 15] = 2.0, 2.0
    return ScenePack(meshes, inst, mats, camera(), light, np.float32([.05, .07, .1]))
