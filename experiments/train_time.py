import os
import sys

# Add the parent directory to the system path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
from example_systems import get_similar_LTIs
from DFORM import Training
import pickle

all_N = range(10, 101, 10)
all_times = []
nBatch = 6000

for N in all_N:
    print(f"Training for N={N}")
    f1, f2, _ = get_similar_LTIs(N, dvc="cuda")
    start_time = time.time()
    Training(f1, f2, all_dims=(N, 2 * N, N), nBatch=nBatch, verbose=False, vis=False)
    all_times.append(time.time() - start_time)

print(all_times)

# Save the results
with open(sys.argv[1], "wb") as f:
    pickle.dump({"N": all_N, "times": all_times}, f)