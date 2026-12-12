"""Build step: check the API imports cleanly and download the search model, so the first search after a
deploy (or after a free instance wakes up) does not wait for the download.

    python -m api.warm          (render.yaml's buildCommand and api/Dockerfile run it)
"""
from __future__ import annotations

import time


def main() -> None:
    t = time.perf_counter()
    import api.main  # noqa: F401  (fail the build, not the first request, if an import is broken)
    from vroomcheck.detection.embed import embed_texts, engine

    vec = embed_texts(["the car lost power on the highway"])
    print(f"API imports OK; search model ready ({engine()}, {vec.shape[1]} dimensions) in {time.perf_counter() - t:.1f}s")


if __name__ == "__main__":
    main()
