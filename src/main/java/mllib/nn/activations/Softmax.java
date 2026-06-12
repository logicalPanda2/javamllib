package mllib.nn.activations;

import mllib.linalg.Vector;

public class Softmax implements Activation {
    public static final Softmax INSTANCE = new Softmax();

    private Softmax() {}

    public Vector activate(Vector z) {
        if(z == null) {
            throw new NullPointerException();
        }
        
        var a = new float[z.getDims()];
        var data = z.getData();

        float max = 0.0f;
        for(int i = 0; i < z.getDims(); i++) {
            if(data[i] > max) {
                max = data[i];
            }
        }

        float sum = 0.0f;
        for(int i = 0; i < z.getDims(); i++) {
            a[i] = (float)Math.exp(data[i] - max);
            sum += a[i];
        }

        for(int i = 0; i < z.getDims(); i++) {
            a[i] /= sum;
        }

        return new Vector(z.getDims(), 0, 0, a);
    }

    public Vector gradient(Vector a) {
        if(a == null) {
            throw new NullPointerException();
        }

        var grad = new float[a.getDims()];
        for(int i = 0; i < a.getDims(); i++) {
            grad[i] = 1;
        }

        // var grad = new float[a.getDims() * a.getDims()];
        // var data = a.getData();
        // for(int i = 0; i < a.getDims(); i++) {
        //     for(int j = 0; j < a.getDims(); j++) {
        //         grad[i * a.getDims() + j] = data[i] * ((i == j ? 1 : 0) - data[j]);
        //     }
        // }

        return new Vector(a.getDims(), 0, 0, grad);
    }
}
