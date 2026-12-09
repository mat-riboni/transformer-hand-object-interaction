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

        with open(dst, "wb") as f:
            pickle.dump(data, f)


if __name__== "__main__":
    main(sys.argv[1],  sys.argv[2])