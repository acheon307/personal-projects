import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import torch
import torch.optim as optim
import torchvision.transforms as T
import torchvision.transforms.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score
import time
from datetime import date, datetime
import pandas as pd
import random
from skimage.morphology import remove_small_holes
from pathlib import Path


# CLASS SHOULD NOT HOLD DATASETS AS ATTRIBUTES

# Automatically select GPU if available, otherwise CPU
if torch.backends.mps.is_available():      # Mac GPU (Apple Silicon)
    device = torch.device("mps")
elif torch.cuda.is_available():            # NVIDIA GPU (Windows/Linux)
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


print("Begin")
 
# Get the project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset paths
img_path = BASE_DIR / "dust-storm-dataset" / "images"
anno_path = BASE_DIR / "dust-storm-dataset" / "annotations"

print("Getting images from ", img_path)
print("Getting annos from ", anno_path)

# MAKE LIST OF IMAGES

# imports the first num_img images and annotations from specified paths and puts them in a list

def image_import(path_image, path_anno, num_img=79):

    image_list = []
    anno_list = []

    for file in sorted(os.listdir(path_image))[:num_img]:
        image_path = os.path.join(path_image, file)
        image = Image.open(image_path)
        img_data = np.array(image)
        anno_name = file[:-4]+"_GT.png"

        for anno_file in sorted(os.listdir(path_anno)):
            if (anno_file == anno_name):
                annotation_path = os.path.join(path_anno, anno_file)
                anno = Image.open(annotation_path)
                anno_data = np.array(anno)
            else:
                continue
        image_list.append(img_data)
        anno_list.append(anno_data)
    
    return image_list, anno_list
    
# NOTATION FOR IMAGE SHAPES
# Im means the image number
# C means channels
# H means height
# W means width

# DO YOU WANT IT TO RUN A GRID SEARCH
GRID_SEARCH = False

images, annos = image_import(img_path, anno_path)     # images: list of HxWxC, annos: list of HxW
print("Images and annos read in")

# split into train and test
image_nums = np.arange(len(images))   # keep of image numbers, since the images will be shuffled
images_train, images_test, annos_train, annos_test, img_nums_train, img_nums_test = train_test_split(images,annos,image_nums,test_size=0.3,random_state=None,shuffle=True)
    
num_train = len(img_nums_train)
num_test = len(img_nums_test)

# PARAMETERS AND SETTINGS

flip = False   # whether to flip "portrait" images so they are all "landscape"
pad = False    # whether to add padding before resizing
  
fill_holes = False    # whether small holes in the predicted dust storm should be filled

sigmoid = True   # whether sigmoid function should be applied to output 

resize_width = 512  # what dimensions to resize the images to
resize_height = 512  # what dimensions to resize the images to
  
learning_rate = 0.002    # initial learning rate to give to optimizer
max_t = 100  #  max iterations      
    
neg_punishment = 1.5     # how much to punish false negatives compared to false positives
dice_loss_coef = 0.5      # how much to use dice loss function (0-1)

class DustStormCNN():
    
    def __init__(self, flip, pad, fill_holes, resize_h, resize_w, sigmoid, learning_rate, max_iters, neg_punishment, dice_loss_coef):
        self.flip = flip
        self.pad = pad
        self.fill_holes = fill_holes
        self.resize_h = resize_h
        self.resize_w = resize_w
        self.sigmoid = sigmoid
        self.learning_rate = learning_rate
        self.max_iters = max_iters
        self.neg_punishment = neg_punishment
        self.dice_loss_coef = dice_loss_coef
        
    # Required for GridSearchCV
    def get_params(self, deep=True):
        return {
            "flip": self.flip,
            "pad": self.pad,
            "fill_holes": self.fill_holes,
            "resize_h": self.resize_h,
            "resize_w": self.resize_w,
            "sigmoid": self.sigmoid,
            "learning_rate": self.learning_rate,
            "max_iters": self.max_iters,
            "neg_punishment": self.neg_punishment,
            "dice_loss_coef": self.dice_loss_coef
        }

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self
        
    def process_images_train(self, ims, ans):

        # convert images to torch tensors and do resizing
        num_ims = len(ims)
        
        # resize each image to 512 x 512
        # this means images will be rescaled to be squares
        
        change_size = T.Compose([
        T.Resize((self.resize_h, self.resize_w), interpolation=T.InterpolationMode.NEAREST)       
        ])
        
        images_torched = [torch.from_numpy(img).permute(2, 0, 1).float() for img in ims]    # list of C x H x W
        annos_torched = [torch.from_numpy(a).unsqueeze(0).float() for a in ans]   # list of C x H x W

        # get size of each image (anno dimesions = image dimensions so just getting anno size works)
        anno_dims = []

        flip_list = []
        it = 0

        for anno in annos_torched:
            _, a_height, a_width = anno.shape  
            if self.flip:
                if a_height > a_width: 
                    flip_list.append(True)
                    anno = anno.permute(0,2,1)
                    annos_torched[it] = anno
                    _, a_height, a_width = anno.shape
                else: flip_list.append(False)
            it += 1
            anno_dims.append((a_height, a_width))
            
        heights, widths = zip(*anno_dims)

        if self.flip:
            for i in range(num_ims):
                if flip_list[i]: images_torched[i] = images_torched[i].permute(0,2,1)
        
        pad_list = [0] * num_ims   
        if self.pad:
            for i in range(num_ims):
                height, width = anno_dims[i]
                dim_diff = width-height
                height_pad = int(np.floor(dim_diff/2))
                pad_list[i] = height_pad
                pad_color = images_torched[i].mean(dim=(1,2)).int().tolist()
                
                add_pad_im = T.Compose([
                    T.ToPILImage(),
                    T.Pad(padding=[0,height_pad, 0,height_pad], fill = pad_color),
                    # T.Pad(padding=[width_pad,height_pad, width_pad,height_pad])
                    T.ToTensor()
                ])
                add_pad_an = T.Compose([
                    T.Pad(padding=[0,height_pad, 0,height_pad]),
                ])
                images_torched[i] = add_pad_im(images_torched[i])
                annos_torched[i] = add_pad_an(annos_torched[i]) 
            
        images_sized = [change_size(img) for img in images_torched]   # resize
        image_stack = torch.stack(images_sized)   # Im x C x H x W

        annos_sized = [change_size(a) for a in annos_torched]
        anno_stack = torch.stack(annos_sized)    # Im x C x H x W
        
        dimension_dict = {"heights": heights, "widths": widths, "dims": anno_dims, "flip": flip_list, "pad": pad_list}


        return image_stack, anno_stack, dimension_dict
    
    def process_images_pred(self, ims):

        # convert images to torch tensors and do resizing
        num_ims = len(ims)
        
        # resize each image to 256 x 256
        # this means images will be rescaled to be squares
        change_size = T.Compose([    
        T.Resize((self.resize_h, self.resize_w), interpolation=T.InterpolationMode.NEAREST)  
        ])
        
        images_torched = [torch.from_numpy(img).permute(2, 0, 1).float() for img in ims]    # list of C x H x W

        # get size of each image (anno dimesions = image dimensions so either size works)
        image_dims = []

        flip_list = []
        it = 0

        for img in images_torched:
            _, i_height, i_width = img.shape  
            if self.flip:
                if i_height > i_width: 
                    flip_list.append(True)
                    img = img.permute(0,2,1)
                    images_torched[it] = img
                    _, i_height, i_width = img.shape
                else: flip_list.append(False)
            it += 1
            image_dims.append((i_height, i_width))
            
        heights, widths = zip(*image_dims)
        
        pad_list = [0] * num_ims   
        if self.pad:
            for i in range(num_ims):
                height, width = image_dims[i]
                dim_diff = width-height
                height_pad = int(np.floor(dim_diff/2))
                pad_list[i] = height_pad
                pad_color = images_torched[i].mean(dim=(1,2)).int().tolist()
                add_pad = T.Compose([
                    T.ToPILImage(),
                    T.Pad(padding=[0,height_pad, 0,height_pad], fill=pad_color),
                    T.ToTensor()
                ])
                images_torched[i] = add_pad(images_torched[i])
            
        images_sized = [change_size(img) for img in images_torched]   # resize
        image_stack = torch.stack(images_sized)   # Im x C x H x W
        
        dimension_dict = {"heights": heights, "widths": widths, "dims": image_dims, "flip": flip_list, "pad": pad_list}

        return image_stack, dimension_dict
    
    def post_process(self, anno_pred, dim_dict): 
        # at this point the images are still 256 x 256
        # we will "resize" the images back to their original images 
        anno_pred = anno_pred.detach() #dim: im#,c,h,w for tensor format

        anno_pred_original_size = []
        
        for i in range(len(anno_pred)):
            if self.pad:
                change_size_back = T.Compose([
                    T.Resize((dim_dict["widths"][i], dim_dict["widths"][i]), interpolation=T.InterpolationMode.NEAREST),
                ])
            else:
                change_size_back = T.Compose([
                    T.Resize(dim_dict["dims"][i], interpolation=T.InterpolationMode.NEAREST)       #h,w for tensor format
                ])
            
            pred = change_size_back(anno_pred[i]) # c,h,w for tensor format
            if self.sigmoid: pred = torch.sigmoid(pred)
            if self.pad: pred = F.crop(pred, top = dim_dict["pad"][i], left = 0, height = dim_dict["heights"][i], width = dim_dict["widths"][i])
            if self.flip:  
                if dim_dict["flip"][i]: 
                    pred = pred.permute(0,2,1)
            pred = pred.permute(1,2,0).numpy() # h,w,c for image format
            if self.fill_holes:
                pred = np.expand_dims(remove_small_holes((pred > 0.5).squeeze(2), area_threshold=100).astype(int), axis=2)
            anno_pred_original_size.append(pred)
        
        return anno_pred_original_size

    # torch cnn
    def fit(self, X, Y):
        
        # print("learning rate = ", self.learning_rate)
        
        x, y, _ = self.process_images_train(X, Y)
        
        ## normalize/standardization
        x = x / 255
        y = y / 255   # black and white is 0-255, transform to 0-1

        '''
        # # GPU Acceleration with Nvidia
        # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # print("Using device:", device)

        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
            
        '''

        x = x.to(device)
        y = y.to(device)

        # initialize model
        model = torch.nn.Sequential(
        torch.nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1),
        torch.nn.BatchNorm2d(num_features=16),
        torch.nn.ReLU(), 
        torch.nn.MaxPool2d(2),
        torch.nn.Conv2d(in_channels=16, out_channels=1, kernel_size=3, padding=1),
        torch.nn.Upsample(scale_factor=2)
        ).to(device)
        
        # GPU Acceleration with Nvidia
        model = model.to(device)
        
        # initialize optimizer
        optimizer = optim.Adam(list(model.parameters()), lr = self.learning_rate)
        
        # initialize loss function
        bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([self.neg_punishment]))  # punishes classifying no dust storm
     
        def dice_loss(pred, target):
            # average over images
            '''
            pred = torch.sigmoid(pred)
            dices = np.zeros(len(pred))
            for i in range(len(pred)):
                numerator = 2 * (pred[i] * target[i]).sum()
                denominator = pred[i].sum() + target[i].sum()
                dice_score = numerator / denominator
                dices[i] = dice_score
            mean_dice = torch.mean(torch.from_numpy(dices))
            return torch.log(torch.cosh(mean_dice))
            '''
            # overall
            pred = torch.sigmoid(pred)
            numerator = 2 * (pred * target).sum()
            denominator = pred.sum() + target.sum()
            dice_score = numerator / denominator
            return torch.log(torch.cosh(1-dice_score))
        
        last = 1.0
        update = 1.0 
        t = 0   # iteration counter
        
        tbeg = time.time()
        print("---- begin training")
        
        iters = []
        f1_iter = []
        
        while (t<self.max_iters and update>0.0000000001):
            
            # Forward pass
            y_pred = model(x)
            
            f1s = []
            for i in range(len(y_pred)):
                pred = (torch.sigmoid(y_pred[i]) > 0.5).float()
                target = y[i].float()
                tp = (pred * target).sum()
                fp = (pred * (1-target)).sum()
                fn = ((1-pred) * target).sum()
                P = tp / (tp + fp + 1e-6)
                R = tp / (tp + fn + 1e-6)
                f1 = (2 * P * R) / (P + R + 1e-6)
                f1s.append(f1.item())
                
            f1_iter.append(np.mean(f1s))
            
            # option to change negative punishment after certain number of iterations

            if t == 20: 
                # print("Updating neg_punishment at iteration 20")

                self.neg_punishment = 1.0  # change value

                bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([self.neg_punishment]))
            
            loss = (1-self.dice_loss_coef) * bce(y_pred, y) + self.dice_loss_coef * dice_loss(y_pred, y)
            
            if t % 10 == 0:
                print("iter # ", t, "    loss size = ", loss.item())
                
            # Backward pass
            # Zero the gradients before running the backward pass.
            optimizer.zero_grad()
        
            loss.backward()
            optimizer.step()
            
            update = abs(last-loss.item())
            last = loss.item()
            
            iters.append(t)
            
            t += 1
        
        tend = time.time()
        tdelay = tend-tbeg
        self.training_time = tdelay
        
        self.f1_iter = f1_iter
        self.iters = iters
        
        print("---- end training")
        print("final # of iterations : ", t)
        print("training time : ", round(tdelay, 2), " seconds")
        print("\n") 
        
        self.model = model
        
        return self

    def predict(self, X):
        self.model.eval()
        x, dim_dict = self.process_images_pred(X)
        self.dim_dict = dim_dict
        x = x.to(device)
        with torch.no_grad():
            y = self.model(x).to(device).cpu()
        Y = self.post_process(y, dim_dict)
        y_pred = []
        for i in range(len(Y)):
            y_pred.append(np.squeeze((Y[i] > 0.5).astype(int)))
        return y_pred

# train and predict 
                                      
dust_cnn = DustStormCNN(flip, pad, fill_holes, resize_height, resize_width, sigmoid, learning_rate, max_t, neg_punishment, dice_loss_coef)

# grid search

if GRID_SEARCH:   

    # ACCURACY METRIC FOR GRID SEARCH
    def F1_score(y_actual, y_predicted):
        n = len(y_actual)
        F1_scores = []
        for i in range(n):
            y_act = (y_actual[i] == 255).astype(int)
            y_pred = np.squeeze((y_predicted[i] > 0.5).astype(int))
            pixel_precision = np.sum(((y_pred == y_act) & (y_pred == 1)).astype(float)) / (np.sum(y_pred.astype(float)) + 1e-6)
            pixel_recall = np.sum(((y_pred == y_act) & (y_pred == 1)).astype(float)) / (np.sum(y_act.astype(float)) + 1e-6)
            if np.sum(y_pred != 0): F1_score = (2 * pixel_precision * pixel_recall) / (pixel_precision + pixel_recall)
            else: F1_score = 0
            F1_scores.append(F1_score)
        return np.mean(F1_scores)

    F1_scorer = make_scorer(F1_score, greater_is_better=True)

    param_search = {
        # "learning_rate": [0.002, 0.02, 0.2],
        "neg_punishment": [1, 1.5, 2],
        "dice_loss_coef": [0, 0.5],
        # "max_iters": [20, 50, 100], 
        # "resize_h": [128, 256],
        # "resize_w": [128, 256, 512],
        # "flip": [False, True],
        # "pad": [False, True],
        # "fill_holes": [False, True],
        # "sigmoid": [False, True],
        }

    print("begin grid search")

    grid_search = GridSearchCV(estimator=dust_cnn, param_grid=param_search, scoring=F1_scorer, cv=3, verbose=2)
    grid_search.fit(images_train, annos_train)
    results = grid_search.cv_results_
    results_df = pd.DataFrame(results)
    print("the results are in! \n", results_df)

    # dump results into file
    grid_results_file = "./accuracy_results/GridSearchResults_" + date.today().strftime("%m%d") + "_" + datetime.now().strftime("%H%M%S") + ".csv"
    results_df.to_csv(grid_results_file)
    print("dumped grid search results into ", grid_results_file)

    print("best params : ", grid_search.best_params_)
    print("best F1 score : ", grid_search.best_score_)

else:   # if not doing a grid search, proceed as usual...
    
    dust_cnn.fit(images_train, annos_train)
    anno_pred_train = dust_cnn.predict(images_train)
    dim_dict_train = dust_cnn.dim_dict
    anno_pred_test = dust_cnn.predict(images_test)
    dim_dict_test = dust_cnn.dim_dict
    
    heights_train = dim_dict_train["heights"]
    widths_train = dim_dict_train["widths"]
    heights_test = dim_dict_test["heights"]
    widths_test = dim_dict_test["widths"]

    # PLOT PREDICTION FOR FIRST IMAGE (uncomment to see)
    '''
    plt.imshow((anno_pred_train[6] > 0.5).astype(int), cmap='gray', vmin=0, vmax=1)
    plt.show()
    plt.imshow(annos_train[6], cmap='gray', vmin=0, vmax=255)
    plt.show()
    '''

    ############################################
    ############# Image Graph ##################
    ############################################

    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    # ax1.imshow(anno_pred_train_original_size[0], cmap='gray', vmin=0, vmax=255)
    # ax1.set_title("Train Image")
    # ax1.axis('off')
    # ax2.imshow(anno_pred_test_original_size[0], cmap='gray', vmin=0, vmax=255)
    # ax2.set_title("Test Image")
    # ax2.axis('off')
    # plt.tight_layout()
    # plt.show()
    
    '''
    # plot f1 over iteration
    iters = dust_cnn.iters
    f1_iters = dust_cnn.f1_iter
    
    plt.plot(iters, f1_iters)
    plt.xlabel("iterations")
    plt.ylabel("F1 Score")
    plt.show()
    '''

    # ACCURACY

    # do you want it to dump parameters and accuracy achieved into a file?
    acc_file = False

    # do you want it to print out accuracy for each image?
    acc_img_print = False
    # do you want to dump out per image accuracy into a file?
    acc_img_file = False


    print("Accuracy")
    print("--------")

    print("accuracy (in this case) = (TP + TN) / (TP + TN + FP + FN)")
    print("precision = TP / (TP + FP)")
    print("recall = TP / (TP + FN)")
    print("specificity = TN / (TN + FP)")
    print("\n")

    acc_train = []
    acc_test = []
    precision_train = []
    precision_test = []
    recall_train = []
    recall_test = []
    F1_train = []
    F1_test = []
    specificity_train = []
    specificity_test = []

    # accuracy = # correctly classified pixels / total pixels
    # precision = # of pixels correcly classified as duststorm / # of pixels classified as duststorm
    # recall = # of pixels correcly classified as duststorm / # of pixels with duststorm
    # specificity = # of pixels correctly classified as NOT dustorm / # of pixels with NOT duststorm

    precision_error = False  # occurs when no pixels are predicted to be positive
    precision_error_count = 0

    print("training images :\n")
    for i in range(num_train):
        y_actual = (annos_train[i] == 255).astype(int)
        y_predicted = anno_pred_train[i]
        
        pixel_acc = np.mean((y_predicted == y_actual).astype(float))
        acc_train.append(pixel_acc)
        pixel_acc_pct = round((pixel_acc * 100), 2)
        
        pixel_precision = np.sum(((y_predicted == y_actual) & (y_predicted == 1)).astype(float)) / np.sum(y_predicted.astype(float))
        precision_train.append(pixel_precision)
        if np.sum(y_predicted.astype(float)) == 0:
            precision_error = True
            precision_error_count += 1
        pixel_precision_pct = round((pixel_precision * 100), 2)
        
        pixel_recall = np.sum(((y_predicted == y_actual) & (y_predicted == 1)).astype(float)) / np.sum(y_actual.astype(float))
        recall_train.append(pixel_recall)
        pixel_recall_pct = round((pixel_recall * 100), 2)
        
        pixel_specificity = np.sum(((y_predicted == y_actual) & (~(y_predicted == 1))).astype(float)) / np.sum((~(y_actual == 1)).astype(float))
        specificity_train.append(pixel_specificity)
        pixel_specificity_pct = round((pixel_specificity * 100), 2)
        
        if pixel_precision == 0 or pixel_recall == 0: F1_score = 0
        else: F1_score = (2 * pixel_precision * pixel_recall) / (pixel_precision + pixel_recall)
        F1_train.append(F1_score)
        
        if acc_img_print:
            if img_nums_train[i] < 10: print("image ", img_nums_train[i], "   accuracy = ", pixel_acc_pct, "%")
            else: print("image ", img_nums_train[i], "  accuracy = ", pixel_acc_pct, "%")
            if img_nums_train[i] < 10: print("            precision = ", pixel_precision_pct, "%")
            else: print("            precision = ", pixel_precision_pct, "%")
            if img_nums_train[i] < 10: print("            recall = ", pixel_recall_pct, "%")
            else: print("            recall = ", pixel_recall_pct, "%")
            if img_nums_train[i] < 10: print("            specificity = ", pixel_specificity_pct, "%")
            else: print("            specificity = ", pixel_specificity_pct, "%")
        
    if precision_error: 
        print("WARNING : For ", precision_error_count, " images, no pixels were predicted to contain duststorm.")
        print("Precision will be infinite since it divides by zero")

    print("AVERAGE     accuracy = ", round((np.mean(acc_train) * 100), 2), "%")
    print("AVERAGE     precision = ", round((np.mean(precision_train) * 100), 2), "%")
    print("AVERAGE     recall = ", round((np.mean(recall_train) * 100), 2), "%")
    print("AVERAGE     specificity = ", round((np.mean(specificity_train) * 100), 2), "%")
    print("AVERAGE     F1 score = ", round((np.mean(F1_train) * 100), 2), "%")

    precision_error = False  # occurs when no pixels are predicted to be positive
    precision_error_count = 0

    print("\ntest images :\n")
    for i in range(num_test):
        y_actual = (annos_test[i] == 255).astype(int)
        y_predicted = anno_pred_test[i]
        
        pixel_acc = np.mean((y_predicted == y_actual).astype(float))
        acc_test.append(pixel_acc)
        pixel_acc_pct = round((pixel_acc * 100), 2)
        
        pixel_precision = np.sum(((y_predicted == y_actual) & (y_predicted == 1)).astype(float)) / np.sum(y_predicted.astype(float))
        precision_test.append(pixel_precision)
        if np.sum(y_predicted.astype(float)) == 0:
            precision_error = True
            precision_error_count += 1
        pixel_precision_pct = round((pixel_precision * 100), 2)
        
        pixel_recall = np.sum(((y_predicted == y_actual) & (y_predicted == 1)).astype(float)) / np.sum(y_actual.astype(float))
        recall_test.append(pixel_recall)
        pixel_recall_pct = round((pixel_recall * 100), 2)
        
        pixel_specificity = np.sum(((y_predicted == y_actual) & (~(y_predicted == 1))).astype(float)) / np.sum((~(y_actual == 1)).astype(float))
        specificity_test.append(pixel_specificity)
        pixel_specificity_pct = round((pixel_specificity * 100), 2)
        
        F1_score = (2 * pixel_precision * pixel_recall) / (pixel_precision + pixel_recall)
        F1_test.append(F1_score)

        if acc_img_print:
            if img_nums_test[i] < 10: print("image ", img_nums_test[i], "   accuracy = ", pixel_acc_pct, "%")
            else: print("image ", img_nums_test[i], "  accuracy = ", pixel_acc_pct, "%")
            if img_nums_test[i] < 10: print("            precision = ", pixel_precision_pct, "%")
            else: print("            precision = ", pixel_precision_pct, "%")
            if img_nums_test[i] < 10: print("            recall = ", pixel_recall_pct, "%")
            else: print("            recall = ", pixel_recall_pct, "%")
            if img_nums_test[i] < 10: print("            specificity = ", pixel_specificity_pct, "%")
            else: print("            specificity = ", pixel_specificity_pct, "%")

    if precision_error: 
        print("WARNING : For ", precision_error_count, " images, no pixels were predicted to contain duststorm.")
        print("Precision will be infinite since it divides by zero")
        
    print("AVERAGE     accuracy = ", round((np.mean(acc_test) * 100), 2), "%")
    print("AVERAGE     precision = ", round((np.mean(precision_test) * 100), 2), "%")
    print("AVERAGE     recall = ", round((np.mean(recall_test) * 100), 2), "%")
    print("AVERAGE     specificity = ", round((np.mean(specificity_test) * 100), 2), "%")
    print("AVERAGE     F1 score = ", round((np.mean(F1_test) * 100), 2), "%")

    if acc_file and not(GRID_SEARCH):
        accuracy_and_params = pd.DataFrame(index=[0])
        accuracy_and_params["learning rate"] = learning_rate
        accuracy_and_params["max iterations"] = max_t
        accuracy_and_params["FN punishment"] = neg_punishment
        accuracy_and_params["dice loss coef"] = dice_loss_coef
        accuracy_and_params["flip?"] = int(flip)
        accuracy_and_params["pad?"] = int(pad)
        accuracy_and_params["resize height"] = resize_height
        accuracy_and_params["resize width"] = resize_width
        accuracy_and_params["fill holes?"] = int(fill_holes)
        accuracy_and_params["apply sigmoid?"] = int(sigmoid)
        accuracy_and_params["train accuracy"] = np.mean(acc_train)
        accuracy_and_params["train precision"] = np.mean(precision_train)
        accuracy_and_params["train recall"] = np.mean(recall_train)
        accuracy_and_params["train specificity"] = np.mean(specificity_train)
        accuracy_and_params["train F1"] = np.mean(F1_train)
        accuracy_and_params["test accuracy"] = np.mean(acc_test)
        accuracy_and_params["test precision"] = np.mean(precision_test)
        accuracy_and_params["test recall"] = np.mean(recall_test)
        accuracy_and_params["test specificity"] = np.mean(specificity_test)
        accuracy_and_params["test F1"] = np.mean(F1_test)
        accuracy_and_params["training time"] = dust_cnn.training_time
        
        print(accuracy_and_params.head())
        
        # dump results into file
        acc_params_file = "./accuracy_results/results_and_params" + date.today().strftime("%m%d") + "_" + datetime.now().strftime("%H%M%S") + ".csv"
        accuracy_and_params.to_csv(acc_params_file)
        print("dumped parameters and accuracy into ", acc_params_file)


    if acc_img_file:
        
        accuracy_metrics = pd.DataFrame()
        accuracy_metrics["Image Number"] = list(img_nums_train) + list(img_nums_test)
        accuracy_metrics["Train/Test"] = (["train"] * len(annos_train)) + (["test"] * len(annos_test))
        accuracy_metrics["Height"] = heights_train + heights_test
        accuracy_metrics["Width"] = widths_train + widths_test
        accuracy_metrics["Accuracy"] = acc_train + acc_test
        accuracy_metrics["Precision"] = precision_train + precision_test
        accuracy_metrics["Recall"] = recall_train + recall_test
        accuracy_metrics["F1 Score"] = F1_train + F1_test
        accuracy_metrics["Specificity"] = specificity_train + specificity_test
        
        print(accuracy_metrics.head())

        # dump results into file
        accuracy_results_file = "./accuracy_results/results_per_img_" + date.today().strftime("%m%d") + "_" + datetime.now().strftime("%H%M%S") + ".csv"
        accuracy_metrics.to_csv(accuracy_results_file)
        print("dumped per image accuracy into ", accuracy_results_file)

