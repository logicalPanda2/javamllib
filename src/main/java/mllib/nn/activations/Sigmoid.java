package mllib.nn.activations;

import mllib.linalg.Vector;

public class Sigmoid implements Activation {
    public static final Sigmoid INSTANCE = new Sigmoid();

    private Sigmoid() {}

    public Vector activate(Vector z) {
        if(z == null) {
            throw new NullPointerException();
        }

        var a = new float[z.getDims()];
        var data = z.getData();
        for(int i = 0; i < z.getDims(); i++) {
            a[i] = (float)(1 / (1 + Math.exp(-data[i])));
        }

        return new Vector(z.getDims(), 0, 0, a);
    }

    public Vector gradient(Vector a) {
        if(a == null) {
            throw new NullPointerException();
        }

        var grad = new float[a.getDims()];
        var data = a.getData();
        for(int i = 0; i < a.getDims(); i++) {
            grad[i] = data[i] * (1 - data[i]);
        }

        return new Vector(a.getDims(), 0, 0, grad);
    }
}
