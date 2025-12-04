import os
import sys

# Add the parent directory to the system path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from example_systems import get_sgnvec_matrix, LinearAutonomous
from DFORM import get_topo_sim
import pickle

N = 32
nRep = 10
nBatch = 6000
all_sims = []
sgnvec1 = (N // 4 * 3, N // 4, 0)
sgnvec2 = (N // 4, N // 4 * 3, 0)

f1 = LinearAutonomous(get_sgnvec_matrix(N, sgnvec1, dvc="cuda"))
f2 = LinearAutonomous(get_sgnvec_matrix(N, sgnvec2, dvc="cuda"))
for i in range(nRep):
    print(f"Repetition {i}")
    sim = get_topo_sim(f1, f2, N, ScaleLip=False, nBatch=nBatch)[0]
    print(sim)
    all_sims.append(sim)

# Save the results
with open(sys.argv[1], "wb") as f:
    pickle.dump({"sgnvec1": sgnvec1, "sgnvec2": sgnvec2, "sims": all_sims}, f)