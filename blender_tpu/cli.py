import argparse, json
from .demo import demo_scene
from .scene_compiler.scene_pack import ScenePack
from .runtime.profiler import benchmark
from .runtime.render_queue import RenderSettings
from .runtime.device import enable_compile_cache
from .output.exr_writer import write_exr


def main():
    ap = argparse.ArgumentParser(prog="blender_tpu")
    ap.add_argument("scene", help="'demo' or a ScenePack .npz")
    ap.add_argument("out", help="output .exr")
    for n, d in (("width", 128), ("height", 128), ("spp", 16), ("max-depth", 6), ("warm", 5), ("seed", 0)):
        ap.add_argument(f"--{n}", type=int, default=d)
    ap.add_argument("--bvh-width", type=int, default=4, help="2, 4, 8, 16 ...")
    ap.add_argument("--cache", default=".jax_cache", help="XLA compile cache directory")
    a = ap.parse_args()
    enable_compile_cache(a.cache)
    st = RenderSettings(width=a.width, height=a.height, spp=a.spp, max_depth=a.max_depth, seed=a.seed)
    load = demo_scene if a.scene == "demo" else (lambda: ScenePack.load(a.scene))
    report, image = benchmark(load, st, n_warm=a.warm, width=a.bvh_width)
    write_exr(a.out, image["rgb"])
    print(json.dumps(report, indent=2))
    # note: a .npz scene keeps the camera aspect chosen at export time


if __name__ == "__main__":
    main()
