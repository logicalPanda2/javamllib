package mllib.nn.loss;

import mllib.linalg.Vector;

public interface Loss {
    public float compute(Vector p, Vector y);
    public Vector gradient(Vector p, Vector y);
}
