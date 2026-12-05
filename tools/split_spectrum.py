"""Split GP2/data/spectrum_f16.npy into 8 row chunks (~18 MB each) for transfer."""
import sys, numpy as np, pathlib
d = pathlib.Path(sys.argv[1])
S = np.load(d / "spectrum_f16.npy", mmap_mode="r")
out = d / "spectrum_chunks"; out.mkdir(exist_ok=True)
edges = np.linspace(0, S.shape[0], 9).astype(int)
for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
    np.save(out / f"spectrum_f16_part{i}.npy", np.ascontiguousarray(S[a:b]))
    print(i, a, b)
