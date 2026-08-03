import os
import cv2
import joblib
import numpy as np
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog

from skimage.feature import hog

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================
# DATASET PATH
# ==========================

dataset_path = "PetImages"

data = []
labels = []

categories = ["Cat", "Dog"]


print("Loading Images...")


# ==========================
# LOAD DATA
# ==========================

for category in categories:

    folder_path = os.path.join(
        dataset_path,
        category
    )

    label = categories.index(category)

    count = 0

    image_list = os.listdir(folder_path)

    np.random.shuffle(image_list)


    for image_name in image_list:

        try:

            image_path = os.path.join(
                folder_path,
                image_name
            )

            img = cv2.imread(image_path)


            if img is None:
                continue


            img = cv2.resize(
                img,
                (128,128)
            )


            gray = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2GRAY
            )


            features = hog(
                gray,
                orientations=9,
                pixels_per_cell=(8,8),
                cells_per_block=(2,2),
                block_norm="L2-Hys"
            )


            data.append(features)
            labels.append(label)


            count += 1


            if count >= 1500:
                break


        except Exception:

            continue



X = np.array(data)
y = np.array(labels)



print(
    f"Total Images Loaded: {len(X)}"
)



# ==========================
# SPLIT
# ==========================


X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y

)




# ==========================
# SCALING
# ==========================


print("Scaling Features...")


scaler = StandardScaler()


X_train = scaler.fit_transform(
    X_train
)


X_test = scaler.transform(
    X_test
)



# ==========================
# TRAIN MODEL
# ==========================


print("Training SVM Model...")


model = SVC(

    kernel="rbf",
    C=10,
    gamma="scale",
    probability=True

)


model.fit(
    X_train,
    y_train
)


print(
    "Training Completed!"
)




# ==========================
# SAVE MODEL
# ==========================


joblib.dump(
    model,
    "svm_model.pkl"
)


joblib.dump(
    scaler,
    "scaler.pkl"
)


print(
    "Model Saved Successfully!"
)




# ==========================
# EVALUATION
# ==========================


y_pred = model.predict(
    X_test
)



accuracy = accuracy_score(
    y_test,
    y_pred
)


print("\n======================")
print("MODEL RESULTS")
print("======================")


print(
    f"\nAccuracy: {accuracy*100:.2f}%"
)



print("\nClassification Report:")


print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Cat","Dog"]
    )
)



cm = confusion_matrix(
    y_test,
    y_pred
)


print("\nConfusion Matrix:")

print(cm)



# ==========================
# SAVE GRAPH
# ==========================


if not os.path.exists("graphs"):

    os.makedirs("graphs")



plt.figure(figsize=(5,5))


plt.imshow(
    cm,
    cmap="Blues"
)


plt.title(
    "Confusion Matrix"
)


plt.colorbar()



plt.xticks(
    [0,1],
    ["Cat","Dog"]
)


plt.yticks(
    [0,1],
    ["Cat","Dog"]
)



for i in range(2):

    for j in range(2):

        plt.text(
            j,
            i,
            str(cm[i,j]),
            ha="center",
            va="center"
        )



plt.xlabel("Predicted")
plt.ylabel("Actual")



plt.savefig(
    "graphs/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)


plt.show()




# ==========================
# IMAGE TEST MENU LOOP
# ==========================


while True:


    print("\n======================")
    print("OPTIONS")
    print("======================")
    print("1. Test an Image")
    print("2. Exit")


    choice = input(
        "\nEnter your choice (1/2): "
    )



    if choice == "1":


        root = Tk()

        root.withdraw()



        file_path = filedialog.askopenfilename(

            title="Select Cat or Dog Image",

            filetypes=[
                ("Image Files",
                 "*.jpg *.jpeg *.png *.bmp")
            ]

        )



        if file_path:


            img = cv2.imread(
                file_path
            )


            display_img = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )



            img = cv2.resize(
                img,
                (128,128)
            )


            gray = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2GRAY
            )



            features = hog(

                gray,

                orientations=9,

                pixels_per_cell=(8,8),

                cells_per_block=(2,2),

                block_norm="L2-Hys"

            )



            features = scaler.transform(

                features.reshape(1,-1)

            )



            prediction = model.predict(
                features
            )[0]



            probability = model.predict_proba(
                features
            )[0]



            confidence = max(probability)*100



            result = (
                "Cat"
                if prediction == 0
                else "Dog"
            )



            plt.imshow(
                display_img
            )


            plt.title(
                f"Prediction: {result}\nConfidence: {confidence:.2f}%"
            )


            plt.axis("off")

            plt.show()



            print(
                "\nPrediction:",
                result
            )


            print(
                f"Confidence: {confidence:.2f}%"
            )



        else:

            print(
                "No image selected"
            )




    elif choice == "2":


        print(
            "\nProject Completed Successfully!"
        )

        break




    else:

        print(
            "Invalid Choice! Enter 1 or 2"
        )