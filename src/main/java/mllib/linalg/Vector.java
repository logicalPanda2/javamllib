package mllib.linalg;

import java.util.Random;

public class Vector {
    private float[] data;
    private int rows;

    public Vector(int r, float min, float max, float[] d) {
        var rand = new Random();

        if(d == null) {
            var randData = new float[r];
            for(int i = 0; i < r; i++) {
                randData[i] = (max - min) * rand.nextFloat() + min;
            }
            
            this.data = randData;
        } else {
            this.data = d;
        }
        this.rows = r;
    }

    public static Vector matrixVector(Matrix m, Vector v) {
        if(m == null || v == null) {
            throw new NullPointerException();
        }
        if(m.getCols() != v.rows) {
            throw new DimensionMismatchException(
                String.format(
                    "Cannot multiply M and V together as M has %d cols but V has %d dimensions",
                    m.getCols(), v.rows
                )
            );
        }

        var result = new float[m.getRows()];
        var matrixData = m.getData();
        for(int i = 0; i < m.getRows(); i++) {
            float sum = 0;
            for(int j = 0; j < v.rows; j++) {
                sum += matrixData[i][j] * v.data[j]; 
            }
            result[i] = sum;
        }

        return new Vector(m.getRows(), 0, 0, result);
    }
    public static Vector add(Vector a, Vector b) {
        if(a == null || b == null) {
            throw new NullPointerException();
        }
        if(a.rows != b.rows) {
            throw new DimensionMismatchException(
                String.format(
                    "Cannot add A and B together as A has %d dimensions but B has %d dimensions",
                    a.rows, b.rows
                )
            );
        }

        var result = new float[a.rows];
        for(int i = 0; i < a.rows; i++) {
            result[i] = a.data[i] + b.data[i];
        }

        return new Vector(a.rows, 0, 0, result);
    }
    public static Vector sub(Vector a, Vector b) {
        if(a == null || b == null) {
            throw new NullPointerException();
        }
        if(a.rows != b.rows) {
            throw new DimensionMismatchException(
                String.format(
                    "Cannot subtract B from A as A has %d dimensions but B has %d dimensions",
                    a.rows, b.rows
                )
            );
        }

        var result = new float[a.rows];
        for(int i = 0; i < a.rows; i++) {
            result[i] = a.data[i] - b.data[i];
        }

        return new Vector(a.rows, 0, 0, result);
    }
    public static Vector elementwise(Vector a, Vector b) {
        if(a == null || b == null) {
            throw new NullPointerException();
        }
        if(a.rows != b.rows) {
            throw new DimensionMismatchException(
                String.format(
                    "Cannot multiply A and B as A has %d dimensions but B has %d dimensions",
                    a.rows, b.rows
                )
            );
        }

        var result = new float[a.rows];
        for(int i = 0; i < a.rows; i++) {
            result[i] = a.data[i] * b.data[i];
        }

        return new Vector(a.rows, 0, 0, result);
    }
    public static Matrix outer(Vector a, Vector b) {
        if(a == null || b == null) {
            throw new NullPointerException();
        }

        var result = new float[a.rows][b.rows];
        for(int i = 0; i < a.rows; i++) {
            for(int j = 0; j < b.rows; j++) {
                result[i][j] = a.data[i] * b.data[j];
            }
        }

        return new Matrix(a.getDims(), b.getDims(), 0, 0, result);
    }
    public static Matrix convert(Vector v, int r, int c) {
        if(v == null) {
            throw new NullPointerException();
        }
        if(v.getDims() != (r * c)) {
            throw new DimensionMismatchException(
                String.format(
                    "Cannot convert V to a matrix as V has %d dimensions but %d * %d, or %d elements need to be in result M",
                    v.getDims(), r, c, r * c
                )
            );
        }

        var result = new float[r][c];
        var vData = v.getData();
        for(int i = 0; i < r; i++) {
            for(int j = 0; j < c; j++) {
                result[i][j] = vData[i * c + j];
            }
        }
        
        return new Matrix(r, c, 0, 0, result);
    }

    public int getDims() {
        return this.rows;
    }
    public float[] getData() {
        return this.data;
    }
}
