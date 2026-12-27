"""Fake depsgraph: checks instancing and to_mesh/to_mesh_clear pairing. Not a substitute for Blender."""
from types import SimpleNamespace as NS
import numpy as np
from blender_tpu.blender_frontend.extract_scene import extract_geometry, _Materials


class Coll(list):
    def __init__(self, n, **data):
        super().__init__([None] * n); self.data = data
    def foreach_get(self, attr, out):
        out[:] = np.asarray(self.data[attr]).ravel()


def test_instancing_shares_mesh_and_clears():
    calls = []
    me = NS(vertices=Coll(3, co=[[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
            loop_triangles=Coll(1, vertices=[0, 1, 2], loops=[0, 1, 2], material_index=[0]),
            corner_normals=Coll(3, vector=[[0, 0, 1]] * 3),
            uv_layers=NS(active=None), calc_loop_triangles=lambda: None)
    data = NS(as_pointer=lambda: 42)
    obj = NS(type="MESH", name_full="t", data=data, material_slots=[], pass_index=7,
             to_mesh=lambda: calls.append("mesh") or me, to_mesh_clear=lambda: calls.append("clear"))
    dg = NS(object_instances=[NS(object=obj, show_self=True, matrix_world=np.eye(4)) for _ in range(3)])
    meshes, inst = extract_geometry(dg, _Materials([]))
    assert len(meshes) == 1 and list(inst.mesh_id) == [0, 0, 0] and calls == ["mesh", "clear"]
