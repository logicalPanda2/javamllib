package mllib.nn.activations;

import mllib.linalg.Vector;
import mllib.linalg.Matrix;

public class Softmax {
    public static Vector activate(Vector z) {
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
            a[i] = (int)Math.exp(data[i] - max);
            sum += a[i];
        }

        for(int i = 0; i < z.getDims(); i++) {
            a[i] /= sum;
        }

        return new Vector(z.getDims(), 0, 0, a);
    }

    public static Matrix gradient(Vector z) {
        var grad = new float[z.getDims()][z.getDims()];
        var data = z.getData();
        for(int i = 0; i < z.getDims(); i++) {
            for(int j = 0; j < z.getDims(); j++) {
                grad[i][j] = data[i] * ((i == j ? 1 : 0) - data[j]);
            }
        }

        return new Matrix(z.getDims(), z.getDims(), 0, 0, grad);
    }
}
