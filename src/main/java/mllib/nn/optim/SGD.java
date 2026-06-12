package mllib.nn.optim;

import mllib.linalg.Vector;
import mllib.linalg.Matrix;
import mllib.linalg.DimensionMismatchException;

public class SGD implements Optimizer {
    public static final SGD INSTANCE = new SGD();

    private SGD() {}

    public Matrix step(Matrix W, Matrix dW, float lr) {
        if(W == null || dW == null) {
            throw new NullPointerException();
        }
        if(W.getRows() != dW.getRows()) {
            throw new DimensionMismatchException(
                String.format(
                    "Cannot subtract dW from W as W has %d rows but dW has %d rows.",
                    W.getRows(), dW.getRows()
                )
            );
        }
        if(W.getCols() != dW.getCols()) {
            throw new DimensionMismatchException(
                String.format(
                    "Cannot subtract dW from W as W has %d columns but dW has %d columns.",
                    W.getCols(), dW.getCols()
                )
            );
        }

        var result = new float[W.getRows()][W.getCols()];
        var wData = W.getData();
        var dwData = dW.getData();
        for(int i = 0; i < W.getRows(); i++) {
            for(int j = 0; j < W.getCols(); j++) {
                result[i][j] = wData[i][j] - (dwData[i][j] * lr);
            }
        }

        return new Matrix(W.getRows(), W.getCols(), 0, 0, result);
    }
    public Vector step(Vector b, Vector db, float lr) {
        if(b == null || db == null) {
            throw new NullPointerException();
        }
        if(b.getDims() != db.getDims()) {
            throw new DimensionMismatchException(
                String.format(
                    "Cannot subtract db from b as b has %d dimensions but db has %d dimensions.",
                    b.getDims(), db.getDims()
                )
            );
        }

        var result = new float[b.getDims()];
        var bData = b.getData();
        var dbData = db.getData();
        for(int i = 0; i < b.getDims(); i++) {
            result[i] = bData[i] - (dbData[i] * lr);
        }

        return new Vector(b.getDims(), 0, 0, result);
    }
}
