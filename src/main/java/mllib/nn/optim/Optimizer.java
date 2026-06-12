package mllib.nn.optim;

import mllib.linalg.Vector;
import mllib.linalg.Matrix;

public interface Optimizer {
    public Matrix step(Matrix W, Matrix dW, float lr);
    public Vector step(Vector b, Vector db, float lr);
}
