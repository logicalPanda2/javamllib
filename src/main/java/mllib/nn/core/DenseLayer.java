package mllib.nn.core;

import mllib.linalg.Vector;
import mllib.linalg.Matrix;
import mllib.nn.activations.Activation;

public class DenseLayer {
    private Matrix W;
    private Vector b;
    private final Activation f;

    public DenseLayer(
        int inDims, int outDims, 
        float min, float max, 
        Activation activationInstance
    ) {
        this.W = new Matrix(outDims, inDims, min, max, null);
        this.b = new Vector(outDims, min, max, null);
        this.f = activationInstance;
    }

    public Vector forward(Vector x) {
        Vector Wx = Vector.matrixVector(this.W, x);
        Vector z = Vector.add(Wx, this.b);
        Vector a = this.f.activate(z);

        return a;
    }
    public Vector backward(Vector dL_out, Vector activationGradient) {
        Matrix W_T = Matrix.transpose(this.W);
        Vector dL_da = Vector.matrixVector(W_T, dL_out);
        Vector dL_dz = Vector.elementwise(dL_da, activationGradient);

        return dL_dz;
    }

    public void setWeights(Matrix weights) {
        this.W = weights;
    }
    public Matrix getWeights() {
        return this.W;
    }
    public void setBiases(Vector bias) {
        this.b = bias;
    }
    public Vector getBiases() {
        return this.b;
    }
    public Activation getActivationFunction() {
        return this.f;
    }
}
