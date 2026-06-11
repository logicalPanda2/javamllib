package mllib.linalg;

import java.util.Random;

public class Matrix {
    private float[][] data;
    private int rows;
    private int cols;

    public Matrix(int r, int c, float min, float max, float[][] d) {
        var rand = new Random();

        if(d == null) {
            var randData = new float[r][c];
            for(int i = 0; i < r; i++) {
                for(int j = 0; j < c; j++) {
                    randData[i][j] = (max - min) * rand.nextFloat() + min;
                }
            }
            
            this.data = randData;
        } else {
            this.data = d;
        }
        this.rows = r;
        this.cols = c;
    }
    
    public static Matrix mul(Matrix a, Matrix b) {
        if(a == null || b == null) {
            throw new NullPointerException();
        }
        if(a.cols != b.rows) {
            throw new DimensionMismatchException(
                String.format(
                    "Cannot multiply A and B as A has %d columns but B has %d rows. Maybe try a transpose or flipping the order of arguments?",
                    a.cols, b.rows
                )
            );
        }

        int rowsA = a.rows;
        int colsA = a.cols;
        int colsB = b.cols;

        var result = new float[rowsA][colsB];
        for(int i = 0; i < rowsA; i++) {
            for(int k = 0; k < colsA; k++) {
                for(int j = 0; j < colsB; j++) {
                    result[i][k] = a.data[i][j] * b.data[k][j];
                }
            }
        }

        return new Matrix(rowsA, colsB, 0, 0, result);
    }
    public static Matrix add(Matrix a, Matrix b) {
        if(a == null || b == null) {
            throw new NullPointerException();
        }
        if(a.rows != b.rows) {
            throw new DimensionMismatchException(
                String.format(
                    "Cannot sum A and B as A has %d rows but B has %d rows.",
                    a.rows, b.rows
                )
            );
        }
        if(a.cols != b.cols) {
            throw new DimensionMismatchException(
                String.format(
                    "Cannot sum A and B as A has %d columns but B has %d columns.",
                    a.cols, b.cols
                )
            );
        }

        var result = new float[a.rows][a.cols];
        for(int i = 0; i < a.rows; i++) {
            for(int j = 0; j < a.cols; j++) {
                result[i][j] = a.data[i][j] + b.data[i][j];
            }
        }

        return new Matrix(a.rows, a.cols, 0, 0, result);
    }
    public static Matrix sub(Matrix a, Matrix b) {
        if(a == null || b == null) {
            throw new NullPointerException();
        }
        if(a.rows != b.rows) {
            throw new DimensionMismatchException(
                String.format(
                    "Cannot subtract B from A as A has %d rows but B has %d rows.",
                    a.rows, b.rows
                )
            );
        }
        if(a.cols != b.cols) {
            throw new DimensionMismatchException(
                String.format(
                    "Cannot subtract B from A as A has %d columns but B has %d columns.",
                    a.cols, b.cols
                )
            );
        }

        var result = new float[a.rows][a.cols];
        for(int i = 0; i < a.rows; i++) {
            for(int j = 0; j < a.cols; j++) {
                result[i][j] = a.data[i][j] - b.data[i][j];
            }
        }

        return new Matrix(a.rows, a.cols, 0, 0, result);
    }
    public static Matrix transpose(Matrix a) {
        if(a == null) {
            throw new NullPointerException();
        }

        var result = new float[a.cols][a.rows];
        for(int i = 0; i < a.rows; i++) {
            for(int j = 0; j < a.cols; j++) {
                result[j][i] = a.data[i][j];
            }
        }
        
        return new Matrix(a.cols, a.rows, 0, 0, result);
    }
    public static Matrix outer(Vector a, Vector b) {
        if(a == null || b == null) {
            throw new NullPointerException();
        }

        var result = new float[a.getDims()][b.getDims()];
        var aData = a.getData();
        var bData = b.getData();
        for(int i = 0; i < a.getDims(); i++) {
            for(int j = 0; j < b.getDims(); j++) {
                result[i][j] = aData[i] * bData[j];
            }
        }

        return new Matrix(a.getDims(), b.getDims(), 0, 0, result);
    }

    public int getRows() {
        return this.rows;
    }
    public int getCols() {
        return this.cols;
    }
    public float[][] getData() {
        return this.data;
    }
}
