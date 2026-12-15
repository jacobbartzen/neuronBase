#include "neuralNetwork.h"

//Data Parameters
#define INPUT_SIZE 8                //Number of Different Inputs / Parameters
#define TRAINING_SIZE 18000            //How many data points to use for training

int main() {

    //Load Data from CSV File
    dataSet *data = loadCSV("housing.csv", 8, INPUT_SIZE, TRAINING_SIZE);

    //Architecture
    int neuronLayers[] = {32, 32, 1};    //Array of Neuron Counts for Each Layer
    int layers = 3;

    //Create all variables for network on heap and initialize weights and biases
    Network *net = createNetwork(neuronLayers, data, layers);

    //Shuffle Data
    shuffleDataset(data);

    // -------- Variables ----- 
    //Declare any neededed. All variables have default values set in createNetwork function, but can be changed here. More features and variables can be found in createNetwork for more advanced control.
    net->EPOCHS = 100;                  //Amount of Times to Go Through Entire Dataset
    net->LEARNING_RATE = 0.0006;            //How Fast Weights change based on Error
    net->PRINT_INTERVAL = 10;           //How Often to Print Results (in Epochs)

    //Optimizer
    net->optimizer = 'N';
    //A = Adam Optimizer | Optimal Learning Rate = 0.0003
    //R = RMSProp        | Optimal Learning Rate = 0.00005
    //M = Momentum       | Optimal Learning Rate = 0.0004
    //N = None           | Optimal Learning Rate = 0.0004

    //Activation Function
    net->activationFunction = 'L';
    //L = Leaky ReLU
    //R = ReLU
    //S = Sigmoid

    //Normalization
    net->normalization = 'Z';
    //Z = Z-Score Standardization
    //M = Max-Abs Scaling
    //N = None

    //Loss Function
    net->lossFunction = 'P';
    //S = MSE (Mean Squared Error)
    //P = MAPE (Mean Absolute Percentage Error)

    //Load Weights from networkWeights.bin - Uncomment to load weights
    //if (loadWeights(net, "networkWeights.bin")) printf("Weights loaded successfully.\n");

    //Normalize data using method specified
    normalizeData(net, data);

    //Train Network
    trainNetwork(net, data);

    //Save Weights to networkWeights.bin - Uncomment to save current weights
    //if (saveWeights(net, "networkWeights.bin")) printf("Weights saved successfully.\n");

    //Test Network
    testNetwork(net, data);

    //Try Predicting an Output - change test to be anything
    float test[] = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
    float prediction = predictOutput(net, test, data);

    //Free memory when program is done
    freeMemory(net);

    freeDataSet(data);

    return 0;
}
