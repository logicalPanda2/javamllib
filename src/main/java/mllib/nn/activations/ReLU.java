package mllib.nn.activations;

import mllib.linalg.Vector;

public class ReLU {
    public static Vector activate(Vector z) {
        if(z == null) {
            throw new NullPointerException();
        }

        var a = new float[z.getDims()];
        var data = z.getData();
        for(int i = 0; i < z.getDims(); i++) {
            a[i] = data[i] < 0 ? 0 : data[i];
        }

        return new Vector(z.getDims(), 0, 0, a);
    }

    public static Vector gradient(Vector z) {
        if(z == null) {
            throw new NullPointerException();
        }

        var grad = new float[z.getDims()];
        var data = z.getData();
        for(int i = 0; i < z.getDims(); i++) {
            grad[i] = data[i] < 0 ? 0 : 1;
        }

        return new Vector(z.getDims(), 0, 0, grad);
    }
}
