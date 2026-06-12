package mllib.nn.activations;

import mllib.linalg.Vector;;

public interface Activation {
    public Vector activate(Vector z);
    public Vector gradient(Vector a);
}
