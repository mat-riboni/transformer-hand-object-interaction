# One-time setup: convert the original MANO pkl files (which contain chumpy
# objects, not installable on Python 3.12 + numpy 2) into plain-numpy pkl files
# that HaMeR can load. Run once per hand, from the repo root:
#   python tools/convert_mano_pkl.py \
#     third_party/hamer/_DATA/data/mano/mano_v1_2/models/MANO_RIGHT.pkl \
#     third_party/hamer/_DATA/data/mano/MANO_RIGHT.pkl
#   (same for MANO_LEFT.pkl)

import pickle
import sys

import numpy as np

class ChumpyStub:

    def __setstate__(self, state):
        self.state=state

class NoChumpyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return ChumpyStub
        return super().find_class(module, name) 

def main(src, dst):
    with open(src, "rb") as f:
        data = NoChumpyUnpickler(f, encoding="latin1").load()

        for key, value in data.items():
            if isinstance(value, ChumpyStub):
                s = value.state
                full = np.asarray(s["a"].state["x"])  # full array inside the inner stub
                data[key] = full.ravel()[s["idxs"]].reshape(s["preferred_shape"])

        with open(dst, "wb") as out:
            pickle.dump(data, out)


if __name__== "__main__":
    main(sys.argv[1],  sys.argv[2])