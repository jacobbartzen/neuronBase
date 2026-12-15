#include "neuralNetwork.h"

dataSet* loadCSV(const char *filename, int labelCol, int inputSize, int trainingSize) {
    FILE *file = fopen(filename, "r");
    if (!file) {
        fprintf(stderr, "Error: Could not open %s\n", filename);
        return NULL;
    }

    char line[1024];
    int dataSize = 0;

    // First pass - count rows (skip header)
    fgets(line, sizeof(line), file);  // skip header
    while (fgets(line, sizeof(line), file)) dataSize++;

    // Allocate
    float **x = malloc(dataSize * sizeof(float*));
    float *y = malloc(dataSize * sizeof(float));
    for (int i = 0; i < dataSize; i++) x[i] = malloc(inputSize * sizeof(float));

    // Second pass - read data
    rewind(file);
    fgets(line, sizeof(line), file);  // skip header again

    int row = 0;
    while (fgets(line, sizeof(line), file)) {

        int col = 0;
        char *start = line;

        for (char *p = line; ; p++) {
            if (*p == ',' || *p == '\n' || *p == '\r' || *p == '\0') {
                char saved = *p;
                *p = '\0';

                // Empty field becomes 0.0, otherwise parse the number
                float value = (p == start) ? 0.0f : atof(start);

                if (col == labelCol) y[row] = value;
                else if (col < inputSize) x[row][col] = value;

                col++;
                start = p + 1;

                if (saved == '\n' || saved == '\0') break;
            }
        }

        row++;
    }

    fclose(file);

    dataSet *data = malloc(sizeof(dataSet));
    data->x = x;
    data->y = y;
    data->dataSize = dataSize;
    data->inputSize = inputSize;
    data->trainingSize = trainingSize;
    data->testingSize = dataSize - trainingSize;

    printf("Data Init | Data Size: %i (Training: %i, Testing: %i) | Inputs: %i\n", data->dataSize, data->trainingSize, data->testingSize, data->inputSize);

    return data;
}

dataSet* createDataSet(float *xFlat, float *y, int dataSize, int inputSize, int trainingSize) {
    dataSet *data = malloc(sizeof(dataSet));
    data->dataSize    = dataSize;
    data->inputSize   = inputSize;
    data->trainingSize = trainingSize;
    data->testingSize  = dataSize - trainingSize;

    // Copy labels
    data->y = malloc(sizeof(float) * data->dataSize);
    memcpy(data->y, y, sizeof(float) * data->dataSize);

    // Build float** from the flat row-major layout of the user's 2D array
    data->x = malloc(sizeof(float *) * data->dataSize);
    for (int i = 0; i < data->dataSize; i++) {
        data->x[i] = malloc(sizeof(float) * data->inputSize);
        memcpy(data->x[i], xFlat + i * data->inputSize, sizeof(float) * data->inputSize);
    }

    printf("Data Init | Data Size: %i (Training: %i, Testing: %i) | Inputs: %i\n", data->dataSize, data->trainingSize, data->testingSize, data->inputSize);

    return data;
}

void shuffleDataset(dataSet *data) {
    for (int i = data->dataSize - 1; i > 0; i--) {
        int j = rand() % (i + 1);

        // Swap input rows (just swaps the pointers, no copying)
        float *tmpRow = data->x[i];
        data->x[i] = data->x[j];
        data->x[j] = tmpRow;

        // Swap labels the same way so they stay paired with their inputs
        float tmpY = data->y[i];
        data->y[i] = data->y[j];
        data->y[j] = tmpY;
    }
}

Network* createNetwork(int *neuronLayers, dataSet *data, int layers) {
    Network* net = malloc(sizeof(Network));

    //Find Amount of Layers
    net->layers = layers;

    //Architecture
    net->neuronLayers = neuronLayers;

    //Normalization values
    net->maxValues = malloc(sizeof(float) * (data->inputSize + 1));
    net->meanValues = malloc(sizeof(float) * data->inputSize);
    net->stdValues = malloc(sizeof(float) * data->inputSize);

    // ---------- Loop to declare all arrays needed to heap ----------
    //Weights
    net->W = malloc(sizeof(float **) * net->layers);

    //1st Moment / Velocity for each Weight
    net->Velocity = malloc(sizeof(float **) * net->layers);

    //1st Moment / Velocity for each Bias
    net->VelocityB = malloc(sizeof(float *) * net->layers);

    //2nd Moment / Scaling Factor for each Weight (for Adam Optimizer)
    net->Scaling = malloc(sizeof(float **) * net->layers);

    //2nd Moment / Scaling Factor for each Bias (for Adam Optimizer)
    net->ScalingB = malloc(sizeof(float *) * net->layers);

    //Bias
    net->B = malloc(sizeof(float *) * net->layers);

    //Preactiviation Value
    net->Z = malloc(sizeof(float *) * net->layers);

    //Activation Value
    net->A = malloc(sizeof(float *) * net->layers);

    //Delta for Backpropagation
    net->D = malloc(sizeof(float *) * net->layers);

    for (int i = 0; i < net->layers; i++) {

        //Allocate Memory for Each Layer
        net->W[i] = malloc(sizeof(float *) * neuronLayers[i]);
        net->Velocity[i] = malloc(sizeof(float *) * neuronLayers[i]);
        net->VelocityB[i] = malloc(sizeof(float) * neuronLayers[i]);
        net->Scaling[i] = malloc(sizeof(float *) * neuronLayers[i]);
        net->ScalingB[i] = malloc(sizeof(float) * neuronLayers[i]);
        net->B[i] = malloc(sizeof(float) * neuronLayers[i]);
        net->Z[i] = malloc(sizeof(float) * neuronLayers[i]);
        net->A[i] = malloc(sizeof(float) * neuronLayers[i]);
        net->D[i] = malloc(sizeof(float) * neuronLayers[i]);

        //Create 3d array for Weights and Velocity
        for (int j = 0; j < neuronLayers[i]; j++) {
            net->W[i][j] = malloc(sizeof(float) * ((i == 0) ? data->inputSize : neuronLayers[i - 1]));
            net->Velocity[i][j] = malloc(sizeof(float) * ((i == 0) ? data->inputSize : neuronLayers[i - 1]));
            net->Scaling[i][j] = malloc(sizeof(float) * ((i == 0) ? data->inputSize : neuronLayers[i - 1]));

            //Set all Velocity and Scaling to 0
            net->ScalingB[i][j] = 0;
            net->VelocityB[i][j] = 0;
            for (int k = 0; k < ((i == 0) ? data->inputSize : neuronLayers[i - 1]); k++) {
                net->Velocity[i][j][k] = 0;
                net->Scaling[i][j][k] = 0;
            }
        }
    }

    // ------Default Hyperparameters and Features------

    //Training
    net->EPOCHS = 1000;                  //Amount of Times to Go Through Entire Dataset
    net->LEARNING_RATE = 0.3;            //How Fast Weights change based on Error
    net->PRINT_INTERVAL = 100;           //How Often to Print Results (in Epochs)
    net->MIN_STOPPING_EPOCH = 50;        //Minimum Epochs before Early Stopping can Occur
    net->dropoutChance = 0.5;            //Chance to drop each neuron during training - 0 is 0%, 1 is 100% change of dropping
    net->maxNorm = 1.5;                  //Maximum norm for weights if maxNormRegulation is enabled
    net->momentumDecay = 0.90;           //Momentum factor
    net->scalingDecay = 0.990;           //Scaling factor for learning rate decay
    net->clip = 0.5f;                    //Value to clip gradients for sigmoid activation function to prevent exploding gradients
    net->inputSize = data->inputSize;

    net->eTrainingAvg = 0.0f;
    net->eTestingAvg = 0.0f;

    //Features
    net->earlyStopping = 0;          //Whether to Stop Training if Error stops decreasing
    net->dropout = 0;                //Whether to randomly drop neurons during training to prevent overfitting
    net->maxNormRegulation = 0;       //Whether to cap weights to prevent exploding gradients and overfitting

    //Optimizer, Activation function, Normalization, and Loss Function
    net->optimizer = 'N';
    net->activationFunction = 'L';
    net->normalization = 'M';
    net->lossFunction = 'S';
    net->dataNormalized = 0;

    for (int i = 0; i < data->inputSize + 1; i++) net->maxValues[i] = 1.0f;
    for (int i = 0; i < data->inputSize; i++) {
        net->meanValues[i] = 0.0f;
        net->stdValues[i] = 1.0f;
    }

    // ------ Initialize Weights and Biases ------
    // Seed Random Number Generator
    srand(time(NULL));

    int loops = 0;
    float scale = 0;

    // Initialize Weights and Bias with scaled random values (He Initialization)
    for (int i = 0; i < net->layers; i++) {

        // Inputs size loops for first layer, previous layer size for other layesr
        loops = (i == 0) ? data->inputSize : neuronLayers[i - 1];

        // Scale values based on size of previous layer - sqrt(2 / previous layer size)
        scale = sqrt(2.0f / loops);

        // For each neuron in the layer
        for (int j = 0; j < neuronLayers[i]; j++) {

            // Set Bias to 0
            net->B[i][j] = 0;

            // Set each weight to scaled random value
            for (int k = 0; k < loops; k++) {
                net->W[i][j][k] = (((float)rand() / RAND_MAX) * 2 - 1) * scale;
            }
        }
    }

    //Final Print
    printf("Network Init\n");

    return net;
}

void normalizeData(Network *net, dataSet *data) {
    if (net->dataNormalized) return;

    // Compute normalization statistics from training split only to avoid test leakage
    int statSize = (data->trainingSize > 0 && data->trainingSize <= data->dataSize) ? data->trainingSize : data->dataSize;

    switch (net->normalization) {

        //Z-Score Standardization (inputs standardized; labels scaled by max-abs to keep MAPE well-defined)
        case 'Z': {
            double *sum = calloc(data->inputSize, sizeof(double));
            double *varSum = calloc(data->inputSize, sizeof(double));
            net->maxValues[data->inputSize] = 0.0f;

            for (int i = 0; i < statSize; i++) {
                for (int j = 0; j < data->inputSize; j++) {
                    sum[j] += data->x[i][j];
                }
                if (fabs(data->y[i]) > net->maxValues[data->inputSize])
                    net->maxValues[data->inputSize] = fabs(data->y[i]);
            }

            for (int j = 0; j < data->inputSize; j++) {
                net->meanValues[j] = (float)(sum[j] / statSize);
            }

            for (int i = 0; i < statSize; i++) {
                for (int j = 0; j < data->inputSize; j++) {
                    double diff = data->x[i][j] - net->meanValues[j];
                    varSum[j] += diff * diff;
                }
            }

            for (int j = 0; j < data->inputSize; j++) {
                net->stdValues[j] = (float)sqrt(varSum[j] / statSize);
                if (net->stdValues[j] < 1e-8f) net->stdValues[j] = 1.0f;
            }
            if (net->maxValues[data->inputSize] < 1e-8f) net->maxValues[data->inputSize] = 1.0f;

            for (int i = 0; i < data->dataSize; i++) {
                for (int j = 0; j < data->inputSize; j++)
                    data->x[i][j] = (data->x[i][j] - net->meanValues[j]) / net->stdValues[j];

                data->y[i] /= net->maxValues[data->inputSize];
            }

            free(sum);
            free(varSum);
            printf("Data Normalized | Method: Z-Score Standardization\n");
            break;
        }

        //Max-Abs Scaling
        case 'M':
            for (int i = 0; i < data->inputSize + 1; i++) net->maxValues[i] = 0.0f;

            for (int i = 0; i < statSize; i++) {
                for (int j = 0; j < data->inputSize; j++) {
                    if (fabs(data->x[i][j]) > net->maxValues[j])
                        net->maxValues[j] = fabs(data->x[i][j]);
                }

                if (fabs(data->y[i]) > net->maxValues[data->inputSize])
                    net->maxValues[data->inputSize] = fabs(data->y[i]);
            }

            for (int i = 0; i < data->inputSize + 1; i++) {
                if (net->maxValues[i] < 1e-8f) net->maxValues[i] = 1.0f;
            }

            for (int i = 0; i < data->dataSize; i++) {
                for (int j = 0; j < data->inputSize; j++)
                    data->x[i][j] /= net->maxValues[j];

                data->y[i] /= net->maxValues[data->inputSize];
            }

            printf("Data Normalized | Method: Max-Abs Scaling\n");
            break;

        //None
        case 'N':
        default:
            for (int i = 0; i < data->inputSize + 1; i++) net->maxValues[i] = 1.0f;
            for (int i = 0; i < data->inputSize; i++) {
                net->meanValues[i] = 0.0f;
                net->stdValues[i] = 1.0f;
            }
            printf("Data Normalized | Method: None\n");
            break;
    }

    net->dataNormalized = 1;
}

void trainNetwork(Network *net, dataSet *data) {
    if (!net->dataNormalized) normalizeData(net, data);

    //All varibles needed later
    float eTotal = 0, lastEAvg = 1000, currentGradient = 0, loops = 0, correctedA, correctedB = 0, weightLength = 0;

    //Start Clock
    clock_t start = clock();

    //Network Training Loop
    for (int epoch = 1; epoch <= net->EPOCHS; epoch++) {

        //Reset Average Error for each Epoch
        net->eTrainingAvg = 0.0f;

        //Loop through each data point in training set
        for (int i = 0; i < data->trainingSize; i++) {

            // --- Forward Pass ---
            //For each layer
            for (int j = 0; j < net->layers; j++) {

                //For each neuron
                for (int k = 0; k < net->neuronLayers[j]; k++) {

                    //Dropout - Randomly drop neurons during training to prevent overfitting
                    if (net->dropout && j < net->layers - 1) {

                        //Random chance to drop neuron
                        if (((float)rand() / RAND_MAX) < net->dropoutChance) {

                            //Set value to 0
                            net->A[j][k] = 0;

                            //Exit loop
                            continue;
                        }
                    }

                    //Set neuron value to bias
                    net->Z[j][k] = net->B[j][k];

                    //If first layer, add dot product of all inputs and weights
                    if (j == 0) for (int z = 0; z < data->inputSize; z++) net->Z[j][k] += data->x[i][z] * net->W[j][k][z];

                    //If not first layer, add dot product of all activations from previous layer and weights
                    else for (int z = 0; z < net->neuronLayers[j - 1]; z++) net->Z[j][k] += net->A[j - 1][z] * net->W[j][k][z];

                    //Activation Function
                    switch(net->activationFunction) {

                        //ReLU
                        case 'R':
                            net->A[j][k] = (net->Z[j][k] > 0) ? net->Z[j][k] : 0;
                            break;

                        //Leaky ReLU
                        case 'L':
                            net->A[j][k] = (net->Z[j][k] > 0) ? net->Z[j][k] : 0.01f * net->Z[j][k];
                            break;

                        //Sigmoid
                        case 'S':
                            net->A[j][k] = 1 / (1 + exp(-net->Z[j][k]));
                            break;
                        
                        //None
                        default:
                            net->A[j][k] = net->Z[j][k];
                            break;
                    }
                }
            }

            //Calculate Total Error: Label - Preactivation Output Neuron Value
            eTotal = data->y[i] - net->Z[net->layers - 1][0];

            //Calculate Average Error for Prints
            net->eTrainingAvg += fabs(eTotal / data->y[i]);

            // --- Backpropagation ---
            //Step 1: Calculate Blame for every neuron, starting with output layer

            //Output layer delta based on Loss Function
            switch (net->lossFunction) {

                //MAPE (Mean Absolute Percentage Error)
                case 'P': {
                    float denom = fabsf(data->y[i]);
                    if (denom < 1e-4f) denom = 1e-4f;
                    net->D[net->layers - 1][0] = ((eTotal > 0.0f) ? 1.0f : (eTotal < 0.0f ? -1.0f : 0.0f)) / denom;
                    break;
                }

                //MSE (Mean Squared Error)
                case 'S':
                default:
                    net->D[net->layers - 1][0] = eTotal;
                    break;
            }

            //For each layer
            for (int j = net->layers - 2; j >= 0; j--) {

                //For each neuron
                for (int k = 0; k < net->neuronLayers[j]; k++) {

                    //Set Delta to 0
                    net->D[j][k] = 0.0f;

                    //Sum of Deltas from layer ahead * corresponding weights
                    for (int z = 0; z < net->neuronLayers[j + 1]; z++) {
                        net->D[j][k] += net->D[j + 1][z] * net->W[j + 1][z][k];
                    }

                    //Activation Function Derivative
                    switch (net->activationFunction) {

                        //ReLU Derivative
                        case ('R'):
                            net->D[j][k] *= (net->Z[j][k] > 0) ? 1.0f : 0.0f;
                            break;
                        
                        //Leaky ReLU Derivative
                        case ('L'):
                            net->D[j][k] *= (net->Z[j][k] > 0) ? 1.0f : 0.01f;
                            break;

                        //Sigmoid Derivative
                        case ('S'):
                            net->D[j][k] *= net->A[j][k] * (1 - net->A[j][k]);

                            //Needs gradient clipping
                            if (net->D[j][k] > net->clip) net->D[j][k] = net->clip;
                            if (net->D[j][k] < -net->clip) net->D[j][k] = -net->clip;

                            break;
                        
                        //If no activation function, derivative *= 1;
                    }
                }
            }

            //Step 2: Update Weights and Biases using Deltas
            //For each layer
            for (int j = 0; j < net->layers; j++) {

                //For each neuron
                for (int k = 0; k < net->neuronLayers[j]; k++) {

                    weightLength = 0;

                    //Update Bias
                    switch (net->optimizer) {

                        //Adam Optimizer
                        case 'A':

                            //Calculate 1st and 2nd moments
                            net->VelocityB[j][k] = net->momentumDecay * net->VelocityB[j][k] + (1 - net->momentumDecay) * net->D[j][k];
                            net->ScalingB[j][k] = net->scalingDecay * net->ScalingB[j][k] + (1 - net->scalingDecay) * net->D[j][k] * net->D[j][k];

                            //Bias Correction
                            correctedA = net->VelocityB[j][k] / (1 - pow(net->momentumDecay, epoch));
                            correctedB = net->ScalingB[j][k] / (1 - pow(net->scalingDecay, epoch));

                            //Update Bias
                            net->B[j][k] += net->LEARNING_RATE / (sqrt(correctedB) + 1e-8) * correctedA;
                            break;

                        //RMSProp Optimizer
                        case 'R':

                            //Calculate 2nd moment
                            net->ScalingB[j][k] = net->scalingDecay * net->ScalingB[j][k] + (1 - net->scalingDecay) * net->D[j][k] * net->D[j][k];

                            //Update Bias
                            net->B[j][k] += net->LEARNING_RATE / (sqrt(net->ScalingB[j][k]) + 1e-8) * net->D[j][k];
                            break;

                        //Momentum
                        case 'M':

                            //Calculate Momentum
                            net->VelocityB[j][k] = net->momentumDecay * net->VelocityB[j][k] + (1 - net->momentumDecay) * net->D[j][k];
                            net->B[j][k] += net->VelocityB[j][k] * net->LEARNING_RATE;
                            break;
                        
                        //No Optimizer
                        default:
                            net->B[j][k] += net->LEARNING_RATE * net->D[j][k];
                            break;
                    }
                    
                    //Loops needed to update all weights
                    loops = (j == 0) ? data->inputSize : net->neuronLayers[j - 1];

                    //For each weight
                    for (int z = 0; z < loops; z++) {
                        
                        //Calculate current gradient
                        currentGradient = (j == 0) ? net->D[j][k] * data->x[i][z] : net->D[j][k] * net->A[j - 1][z];

                        //Update Weights
                        switch (net->optimizer) {

                            //Adam Optimizer
                            case 'A':

                                //Calculate 1st and 2nd moments
                                net->Velocity[j][k][z] = net->momentumDecay * net->Velocity[j][k][z] + (1 - net->momentumDecay) * currentGradient;
                                net->Scaling[j][k][z] = net->scalingDecay * net->Scaling[j][k][z] + (1 - net->scalingDecay) * currentGradient * currentGradient;

                                //Bias Correction for Adam
                                correctedA = net->Velocity[j][k][z] / (1 - pow(net->momentumDecay, data->trainingSize * epoch));
                                correctedB = net->Scaling[j][k][z] / (1 - pow(net->scalingDecay, data->trainingSize * epoch));

                                //Update Weight with Adam
                                net->W[j][k][z] += net->LEARNING_RATE / (sqrt(correctedB) + 1e-8) * correctedA;
                                break;

                            //RMSProp Optimizer
                            case 'R':
                            
                                //Calculate 2nd moment
                                net->Scaling[j][k][z] = net->scalingDecay * net->Scaling[j][k][z] + (1 - net->scalingDecay) * currentGradient * currentGradient;

                                //Update Weights
                                net->W[j][k][z] += net->LEARNING_RATE / (sqrt(net->Scaling[j][k][z]) + 1e-8) * currentGradient;
                                break;

                            //Momentum
                            case 'M':

                                //Calculate Momentum
                                net->Velocity[j][k][z] = net->momentumDecay * net->Velocity[j][k][z] + (1 - net->momentumDecay) * currentGradient;

                                //Update Weights
                                net->W[j][k][z] += net->Velocity[j][k][z] * net->LEARNING_RATE;
                                break;

                            //No Optimizer
                            default:
                                net->W[j][k][z] += net->LEARNING_RATE * currentGradient;
                                break;
                        }

                        //Max Norm Regulation - Limit the maximum norm of the weights to prevent exploding gradients
                        if (net->maxNormRegulation) weightLength += net->W[j][k][z] * net->W[j][k][z];
                    }

                    if (net->maxNormRegulation) {
                        weightLength = sqrt(weightLength);
                        if (weightLength > net->maxNorm) {
                            for (int z = 0; z < loops; z++) {
                                net->W[j][k][z] = net->maxNorm;
                            }
                        }
                    }
                }
            }
        }

        //Calculate Average Training Error for Epoch
        net->eTrainingAvg = net->eTrainingAvg * 100 / data->trainingSize;

        //Mark continuous timing and calculate total runtime
        clock_t end = clock();
        double runtime = (double)(end - start) / CLOCKS_PER_SEC;

        //Print Results at set intervals
        if (epoch % net->PRINT_INTERVAL == 0) {

            //Test Network for Print
            testNetwork(net, data);

            //Print Epoch, Average Error, Runtime, and Result
            printf("Epoch: %i | Training Error: %.2f | Testing Error: %.2f | Runtime: %.1f\n", epoch, net->eTrainingAvg, net->eTestingAvg, runtime * 1000);
        }

        //Stop early if error improvement is less than 0.001 and using early stopping
        if (net->earlyStopping && lastEAvg - net->eTrainingAvg < 0.001 && epoch > net->MIN_STOPPING_EPOCH) {
            printf("Stopping Early - Error Improvement: %.4f\n", lastEAvg - net->eTrainingAvg);
            break;
        }

        //Update lastEAvg for Early Stopping Check
        lastEAvg = net->eTrainingAvg;
    }
}

void testNetwork(Network*net, dataSet *data) {
    if (!net->dataNormalized) normalizeData(net, data);

    //Reset Average Error for each Epoch
    net->eTestingAvg = 0.0f;

    //Loop through testing data
    for (int i = data->trainingSize; i < data->dataSize; i++) {

        // For each layer
        for (int j = 0; j < net->layers; j++) {

            // For each neuron
            for (int k = 0; k < net->neuronLayers[j]; k++) {

                //Set neuron value to bias
                net->Z[j][k] = net->B[j][k];

                //If first layer, use inputs
                if (j == 0) for (int z = 0; z < data->inputSize; z++) net->Z[j][k] += data->x[i][z] * net->W[j][k][z];

                //Else, use outputs from previous layer
                else for (int z = 0; z < net->neuronLayers[j - 1]; z++) net->Z[j][k] += net->A[j - 1][z] * net->W[j][k][z];

                //Activation Function
                switch(net->activationFunction) {

                    //ReLU
                    case 'R':
                        net->A[j][k] = (net->Z[j][k] > 0) ? net->Z[j][k] : 0;
                        break;

                    //Leaky ReLU
                    case 'L':
                        net->A[j][k] = (net->Z[j][k] > 0) ? net->Z[j][k] : 0.01f * net->Z[j][k];
                        break;

                    //Sigmoid
                    case 'S':
                        net->A[j][k] = 1 / (1 + exp(-net->Z[j][k]));
                        break;
                    
                    //None
                    default:
                        net->A[j][k] = net->Z[j][k];
                        break;
                }
            }
        }

        //Calculate Abs Average Error
        net->eTestingAvg += fabs((data->y[i] - net->Z[net->layers - 1][0]) / data->y[i]);
    }

    //Calculate Average Error for Epoch
    net->eTestingAvg = net->eTestingAvg * 100 / data->testingSize;
}

float predictOutput(Network *net, float *Inputs, dataSet *data) {
 
    //For each layer
    for (int j = 0; j < net->layers; j++) {

        //For each neuron
        for (int k = 0; k < net->neuronLayers[j]; k++) {

            //Set neuron value to bias
            net->Z[j][k] = net->B[j][k];

            //If first layer, use inputs
            if (j == 0) for (int z = 0; z < data->inputSize; z++) net->Z[j][k] += Inputs[z] * net->W[j][k][z];

            //Else, use outputs from previous layer
            else for (int z = 0; z < net->neuronLayers[j - 1]; z++) net->Z[j][k] += net->A[j - 1][z] * net->W[j][k][z];

            //Activation Function
            switch(net->activationFunction) {

                //ReLU
                case 'R':
                    net->A[j][k] = (net->Z[j][k] > 0) ? net->Z[j][k] : 0;
                    break;

                //Leaky ReLU
                case 'L':
                    net->A[j][k] = (net->Z[j][k] > 0) ? net->Z[j][k] : 0.01f * net->Z[j][k];
                    break;

                //Sigmoid
                case 'S':
                    net->A[j][k] = 1 / (1 + exp(-net->Z[j][k]));
                    break;
                
                //None
                default:
                    net->A[j][k] = net->Z[j][k];
                    break;
            }
        }
    }

    //Print predicted value
    printf("Predicted Value: %.3f\n", net->Z[net->layers - 1][0]);

    //Return Final Output
    return net->Z[net->layers - 1][0];
}

void freeDataSet(dataSet *data) {
    for (int i = 0; i < data->dataSize; i++)
        free(data->x[i]);
    free(data->x);
    free(data->y);
    free(data);
}

void freeMemory(Network *net) {

    //Free Allocated Memory
    for (int i = 0; i < net->layers; i++) {
        for (int j = 0; j < net->neuronLayers[i]; j++) {
            free(net->W[i][j]);
        }
        free(net->W[i]);
        free(net->B[i]);
        free(net->Z[i]);
        free(net->A[i]);
        free(net->D[i]);
    }
    free(net->W);
    free(net->B);
    free(net->Z);
    free(net->A);
    free(net->D);
    free(net->maxValues);
    free(net->meanValues);
    free(net->stdValues);

    printf("Memory Freed: Program Complete\n");
}

int saveWeights(Network *net, const char *filename) {

    FILE *file = fopen(filename, "wb");
    if (!file) {
        fprintf(stderr, "Error: Could not open file %s for writing\n", filename);
        return 0;
    }

    //Write number of layers
    fwrite(&net->layers, sizeof(int), 1, file);

    //Write number of neurons in each layer
    fwrite(net->neuronLayers, sizeof(int), net->layers, file);

    //Write weights and biases
    for (int i = 0; i < net->layers; i++) {
        for (int j = 0; j < net->neuronLayers[i]; j++) {
            fwrite(net->B[i] + j, sizeof(float), 1, file); // Write bias
            int weightCount = (i == 0) ? net->inputSize : net->neuronLayers[i - 1];
            fwrite(net->W[i][j], sizeof(float), weightCount, file); // Write weights
        }
    }

    fclose(file);
    return 1;
}

int loadWeights(Network *net, const char *filename) {

    FILE *file = fopen(filename, "rb");
    if (!file) {
        fprintf(stderr, "Error: Could not open file %s for reading\n", filename);
        return 0;
    }

    //Read number of layers
    int layers;
    fread(&layers, sizeof(int), 1, file);
    if (layers != net->layers) {
        fprintf(stderr, "Error: Layer count mismatch. Expected %d, Read: %d\n", net->layers, layers);
        fclose(file);
        return 0;
    }

    //Read number of neurons in each layer
    int *neuronLayers = malloc(sizeof(int) * layers);
    fread(neuronLayers, sizeof(int), layers, file);
    for (int i = 0; i < layers; i++) {
        if (neuronLayers[i] != net->neuronLayers[i]) {
            fprintf(stderr, "Error: Neuron count mismatch in layer %d. Expected %d, Read: %d\n", i, net->neuronLayers[i], neuronLayers[i]);
            free(neuronLayers);
            fclose(file);
            return 0;
        }
    }
    free(neuronLayers);

    //Read weights and biases
    for (int i = 0; i < net->layers; i++) {
        for (int j = 0; j < net->neuronLayers[i]; j++) {
            fread(net->B[i] + j, sizeof(float), 1, file); // Read bias
            int weightCount = (i == 0) ? net->inputSize : net->neuronLayers[i - 1];
            fread(net->W[i][j], sizeof(float), weightCount, file); // Read weights
        }
    }

    fclose(file);
    return 1;
}