package mllib;

import mllib.linalg.Vector;
import mllib.model.MLP;
import mllib.nn.activations.Softmax;
import mllib.nn.activations.Swish;
import mllib.nn.core.DenseLayer;
import mllib.nn.loss.CrossEntropy;
import mllib.nn.optim.SGD;

public class Main {
    private static final int N_CLASSES = 10;
    private static final int N_EXAMPLES = 10;
    private static final int EPOCH_COUNT = 12000;
    private static final float LEARNING_RATE = 1e-2f;

    private static Vector encode(String str) {
        var result = new float[32];
        for(int i = 0; i < str.length(); i++) {
            result[str.codePointAt(i) - 97] = 1;
        }

        return new Vector(32, 0, 0, result);
    }
    private static Vector[] createLabels(int classes, int n) {
        var labels = new Vector[n];

        for(int i = 0; i < n; i++) {
            var data = new float[classes];
            for(int j = 0; j < classes; j++) {
                if(i == j) {
                    data[j] = 1;
                } else {
                    data[j] = 0;
                }
            }
            labels[i] = new Vector(classes, 0, 0, data);
        }

        return labels;
    }

    public static void main(String[] args) {
        var model = new MLP(
            CrossEntropy.INSTANCE, SGD.INSTANCE, LEARNING_RATE,
            new DenseLayer(32, 16, -0.05f, 0.05f, Swish.INSTANCE),
            new DenseLayer(16, 16, -0.05f, 0.05f, Swish.INSTANCE),
            new DenseLayer(16, N_CLASSES, -0.05f, 0.05f, Softmax.INSTANCE)
        );
        var trainingData = new Vector[]{
            encode("zero"),
            encode("one"),
            encode("two"),
            encode("three"),
            encode("four"),
            encode("five"),
            encode("six"),
            encode("seven"),
            encode("eight"),
            encode("nine"),
        };
        var trainingLabels = createLabels(N_CLASSES, N_EXAMPLES);

        model.train(trainingData, trainingLabels, EPOCH_COUNT);
        model.logEvaluation(trainingData, trainingLabels);
    }
}
