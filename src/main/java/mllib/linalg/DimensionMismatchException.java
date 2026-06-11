package mllib.linalg;

public class DimensionMismatchException extends RuntimeException {
    public DimensionMismatchException(String msg) {
        super(msg);
    }

    public DimensionMismatchException(String msg, Throwable cause) {
        super(msg, cause);
    }
}
