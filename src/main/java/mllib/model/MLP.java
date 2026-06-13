package mllib.model;

import mllib.linalg.Vector;
import mllib.nn.core.DenseLayer;
import mllib.nn.loss.Loss;
import mllib.nn.optim.Optimizer;

public class MLP {
    private DenseLayer[] layers;
    private Loss loss;
    private Optimizer optimizer;
    private float lr;

    public MLP(
        Loss lossInstance,
        Optimizer optimizerInstance,
        float lr, DenseLayer... layers
    ) {
        this.layers = layers;
        this.loss = lossInstance;
        this.optimizer = optimizerInstance;
        this.lr = lr;
    }

    public void train(
        Vector[] examples,
        Vector[] labels,
        int epochs
    ) {
        var forward = new Vector[layers.length + 1];
        var gradients = new Vector[layers.length];

        int it = 0;
        for(int e = 0; e < epochs; e++) {
            for(int x = 0; x < examples.length; x++) {
                forward[0] = examples[x];
                for(int i = 0; i < layers.length; i++) {
                    forward[i + 1] = layers[i].forward(forward[i]);
                }

                gradients[layers.length - 1] = this.loss.gradient(
                    forward[layers.length], labels[x]
                );
                for(int i = layers.length - 1; i > 0; i--) {
                    var dW = Vector.outer(gradients[i], forward[i]);
                    var db = gradients[i];
                    var updatedWeights = optimizer.step(layers[i].getWeights(), dW, lr);
                    var updatedBiases = optimizer.step(layers[i].getBiases(), db, lr);
                    
                    layers[i].setWeights(updatedWeights);
                    layers[i].setBiases(updatedBiases);
                    gradients[i - 1] = layers[i].backward(
                        gradients[i],
                        layers[i].getActivationFunction().gradient(forward[i])
                    );
                }
                it++;
                System.out.print(
                    String.format("Training... epoch %d, iteration %d\r", e + 1, it)
                );
            }
        }

        System.out.println("\nTraining complete.");
    }
    public void logEvaluation(
        Vector[] examples,
        Vector[] labels
    ) {
        var forward = new Vector[layers.length + 1];

        for(int i = 0; i < examples.length; i++) {
            forward[0] = examples[i];
            for(int j = 0; j < layers.length; j++) {
                forward[j + 1] = layers[j].forward(forward[j]);
            }
            var lossValue = loss.compute(forward[layers.length], labels[i]);

            System.out.println("--- PREDICTION " + i + " ---");
            System.out.println("Loss: " + lossValue);
            System.out.println("Truth | Prediction");

            var p = forward[layers.length].getData();
            var y = labels[i].getData();
            for(int j = 0; j < forward[layers.length].getDims(); j++) {
                System.out.println(" " + y[j] + "  | " + p[j]);
            }
        }
    }
    public float[] inference(
        Vector input,
        Vector label
    ) {
        var forward = new Vector[layers.length + 1];

        forward[0] = input;
        for(int i = 0; i < layers.length; i++) {
            forward[i + 1] = layers[i].forward(forward[i]);
        }

        var result = new float[forward[layers.length].getDims() + 1];
        var data = forward[layers.length].getData();
        
        result[0] = loss.compute(forward[layers.length], label);
        for(int i = 1; i < result.length; i++) {
            result[i] = data[i - 1];
        }

        return result;
    }
}
