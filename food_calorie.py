import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

data = []
labels = []

path = "test_food_images"

count = 0

for food in os.listdir(path):

    food_path = os.path.join(path, food)

    for img in os.listdir(food_path):

        if count >= 1000:
            break

        img_path = os.path.join(food_path, img)

        image = cv2.imread(img_path)

        if image is None:
            continue

        image = cv2.resize(image,(64,64))

        data.append(image.flatten())

        labels.append(food)

        count += 1

X = np.array(data)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42
)

model = SVC(kernel="linear")

model.fit(X_train,y_train)

pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test,pred))

calories = {
    "pizza":266,
    "burger":295,
    "ice_cream":207
}

food_item = pred[0]

print("Predicted Food:", food_item)

if food_item in calories:
    print("Estimated Calories:", calories[food_item])