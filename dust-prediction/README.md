# Dust Understanding and Storm Tracking Initiative (DUSTI)
Date Created: 1.1.2027

# Authors and Collaborators 
This project was done for a Machine Learning class at my university. I worked in a team of four amazing peers who worked incredibly hard to complete and present this project. Thank you so much guys!!! It was lovely working with you. :D

Robert Burton, Allison Cheon, Jake Hayenga, and Erin Pryor

## Motivation
From the months of June to September, Arizona experienced an intense monsoon season. Rain and dust filled the cities causing debris, traffic accidents, and power outages. This inspired our team to study the identification, classification, and prediction of dust storms using image processing and neural networks. We developed a machine-learning framework to identify and classify dust storm activity using satellite imagery from NASA's Moderate Resolution Imaging Spectroradiometer (MODIS) aboard the Terra and Aqua Satellites. 


## The Project
We focused on automating dust storm detection through Convolutional Neural Network (CNN) architectures, exploring multiple approaches such as a baseline CNN, ResNet, and DenseNet. We evaluated each model's accuracy and performance. We utilized Compute Unified Device Architecture (CUDA) which improved runtime. This effort lays the foundation for more reliable, scalable, and immediate dust storm monitoring tools that can support both scientific understanding and public safety initiatives. 

## Theory 
### Data Preprocessing
The raw dataset consisted of RGB satellite images and their corresponding annotated masks indicating dust storm regions. These images were obtained from a project called "ELAI_Dust_Storm - Preprocessing" by Nuwan_Sri_Bandara on Kaggle. https://www.kaggle.com/code/nuwansribandara/elai-dust-storm-preprocessing 

The images were of varying dimensions which is fixed later. We separated the files into two lists: one for the original images and one for the annotations. The dataset was then split into training and testing sets using 70% of the data for training and the remaining 30% for testing. 

After separating the images, they were all then resized to a reasonable resolution for GPU memory constraints. Then, they were converted into PyTorch tensors and normalized to the range [0,1] to make scaling and evaluation consistent. To work with PyTorch, all the images needed to have matching dimensions. Thus, the images were resized to squares of side lengths of 512 pixels before being fed to the model.

Mask images were also converted and resized. The data preprocessing step was crucial to making sure the data was compatible for all upcoming neural network architectures presented in this projecct.

### Model Architecture: Convolutional Neural Network (CNN)
The baseline CNN was designed as a single binary classifier (dust or no dust storm) to have an initial model to refer to when comparing future model designs. The model consisted of two convolutional layers. The first layer took the 3-channel RGB immage as an input and extracted 16 feature maps with a 3x3 kernal with padding. A ReLU activation allows the model to recognize edges and textures and identify patterns significant to labeling as a dust storm or not. The second convolutional layer reduces the feature map back down to a single output channel. The Sigmoid activation compresses each pixel into a probability value between 0 and 1. This allows us to analyze each pixel and produce a likelihood map. This is known as shallow feature extraction followed by pixel-wise classification, a structure often used for image classification and detection applications such as ours. 

Hyperparameters impact the behcaior of a model. For our model, the hyperparameters included learning rate, batch size, epochs, optimizers, and loss function. 
- Learning Rate: controls the step size during gradient descent and determines how fast the model updates its weights 
- Batch Size: determines how many samples are processed before updating the parameters and can greatly affect the computation time
- Epoch: a complete run through of the training set that calculates the predictions, loss, and updates weights 
- Optimizer: an aglorithm that updates the model's weights
- Loss Function: the difference between the predicted output and actual output. 

For our baseline model, we chose the Adative Moment (Adam) optimizer which combines both momentum and adaptive learning rates. Other optimizers available in PyTorch include Sotchastic Gradient Descent (SGD), Adagrad, and more but were not fully explored in this project. More information on these can by found on the PyTorch's documentation website. The Binary Cross-Entropy with Logits Loss (BCEWith Logits Loss) function was used for the loss function.

BCE Loss Function:

![BCE](images/bce.png "Equation for BCE Loss Function")

N is the number of observations. $y_i$ is the actual binary label of the $i^th$ observation, and $p_i$ is the predicted probabilty of the $i^th$ obsercation in class 1.

### Training Procedure
Before training, either the GPU or CPU was selected depending on whether a GPU was available or not. The training and testing data was moved to the specified device to make sure the operations are performed in the correct space.

Then, we selected how many iterations the program will perform (the epoch count). For each training loop, the forward and backward propagation functions are performed. In forward propagation (our model), the data works through the network layers applying weights, biases, and the activation functions to determine a prediction. That prediction is compared to a true lable, and the loss function will compute the accuracy of the result. In backward propagation, the gradient of the loss is computed with respect to every weight and bias using the chain rule. The optimizer will then update the parameters based on the gradients. 

### Evaluation Metrics
To determine the performance of our mdoles, each piel was evaluated using standard classification metrics. Accuracy, precision, recall, the F1 score, and the specificity were calculated. These metrics were calculated as an average across images. 

Let: 
- TP = True Positives
- TN = True Negatives
- FP = False Positives
- FN = False Negatives

For Accuracy: 

![accuracy](images/accuracy.png "Equation for accuracy")

Accuracy measure the overall proportion of correct predictions. It is calculated by taking the ratio of the correctly predicted instances to the total number of instances.

For Precision:

![precision](images/precision.png "Equation for precision")

Precision measures how many of the predicted positive instances are actually correct. It focuses on calculating the model’s ability to avoid false positives.

For Recall:

![recall](images/recall.png "Equation for recall")


Recall or Sensitivity is how many actual positive instances the model identifies correctly.

For F1 Score:

![f1score](images/f1score.png "Equation for F1 Score")

The F1 score is the mean of precision and recall to balance false positives and false negatives. This is helpful for imbalance data sets or for when both precision and recall are significant. 

For Specificity:

![specificity](images/specificity.png "Equation for specificity")

Specificity measures the proportion of actual negative instances correctly identified by the model. It is the opposite of recall.

Evaluating these metrics are significant to understanding the performance of our models. We utilized these to either fix model designs or change hyperparameters. These metrics helped us accurately identify both the presence and absence of dust storms, minimizing false alarms and missed events, which is critical for public safety and disaster readiness.


I plan to expand on this project by incoporating more satellite imagery, experimenting with other image processing methods, and machine learning algorithms.
