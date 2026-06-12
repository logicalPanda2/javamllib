package mllib.nn.loss;

import mllib.linalg.Vector;
import mllib.linalg.DimensionMismatchException;

public class CrossEntropy implements Loss {
    public static final float EPSILON = 1e-8f;
    public static final CrossEntropy INSTANCE = new CrossEntropy();
    
    private CrossEntropy() {}

    public float compute(Vector p, Vector y) {
        if(p == null || y == null) {
            throw new NullPointerException();
        }
        if(p.getDims() != y.getDims()) {
            throw new DimensionMismatchException(
                String.format(
                    "Cannot compute the loss value as p has %d classes but y has %d classes",
                    p.getDims(), y.getDims()
                )
            );
        }

        double loss = 0.0;
        var yData = y.getData();
        var pData = p.getData();
        for(int i = 0; i < y.getDims(); i++) {
            loss += yData[i] * Math.log(pData[i] < EPSILON ? EPSILON : pData[i]);
        }

        return -(float)loss;
    }

    public Vector gradient(Vector p, Vector y) {
        if(p == null || y == null) {
            throw new NullPointerException();
        }
        if(p.getDims() != y.getDims()) {
            throw new DimensionMismatchException(
                String.format(
                    "Cannot compute the loss gradient as p has %d classes but y has %d classes",
                    p.getDims(), y.getDims()
                )
            );
        }

        var result = new float[p.getDims()];
        var yData = y.getData();
        var pData = p.getData();
        for(int i = 0; i < y.getDims(); i++) {
            result[i] = -(yData[i] / pData[i]);
        }

        return new Vector(p.getDims(), 0, 0, result);
    }
}
