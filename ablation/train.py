"""Ablation study training script (TensorFlow/Keras). Supports UNet and UNet3+."""
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint
import os
import cv2 as cv
import tensorflow as tf
import yaml
import platform
from tqdm import tqdm

from ablation.dataloader import Dataloader
from ablation.loss import categorical_focal
from ablation.metrics import mIoU

# Load config
_dir = os.path.dirname(__file__)
with open(os.path.join(_dir, 'config.yml'), 'r') as file:
    yaml_data = yaml.safe_load(file)
    Width = yaml_data['data']['image_width']
    Height = yaml_data['data']['image_height']
    epoch = yaml_data['training']['epoch']
    batch_size = yaml_data['training']['batch_size']
    pre_trained_weights = yaml_data['training']['pre_trained_weights']
    class_map = yaml_data['data']['class_map']
    image_path = yaml_data['data']['image_path']
    label_path = yaml_data['data']['label_path']
    Model_Used = yaml_data['training']['model']

# Model selection (only UNet and UNet3+)
if Model_Used == 'UNet':
    from ablation.models.unet import Unet as create_model
elif Model_Used == 'UNet3+':
    from ablation.models.unet3plus import Unet as create_model
else:
    raise ValueError(f"Unsupported model: {Model_Used}. Use 'UNet' or 'UNet3+'")


def preprocessing(image, label=False):
    image = cv.resize(image, (Width, Height))
    one_hot = np.zeros((Height, Width, len(class_map)))
    if label:
        cnt = 0
        for item in class_map:
            temp = np.array(list(reversed(class_map[item])))
            mask = np.all(image == temp, axis=-1)
            oh = len(class_map) * [0]
            oh[cnt] = 1
            one_hot[mask] = np.array(oh)
            cnt += 1
        mask = (one_hot == [0] * len(class_map)).all(axis=2)
        one_hot[mask] = [1] + [0] * (len(class_map) - 1)
        return one_hot
    else:
        image = tf.convert_to_tensor(image, dtype=tf.float32)
        image = image / 255.0
        return image


def train():
    if pre_trained_weights:
        print('Load Pre Trained Weights:', pre_trained_weights)
        model = tf.keras.models.load_model(
            pre_trained_weights,
            custom_objects={'mIoU': mIoU, 'categorical_focal_fixed': categorical_focal})
    else:
        print('Create new Model')
        model = create_model()
    model.summary()

    save_dir = os.path.join(_dir, 'Model_save')
    os.makedirs(save_dir, exist_ok=True)
    checkpoint_cb = ModelCheckpoint(
        os.path.join(save_dir, 'best.h5'), save_weights_only=False, verbose=1)
    history_dir = os.path.join(_dir, 'History')
    os.makedirs(history_dir, exist_ok=True)
    tb_cb = tf.keras.callbacks.TensorBoard(log_dir=history_dir, write_graph=True)

    x_train, x_test, y_train, y_test = train_test_split(
        images, labels, test_size=0.1, random_state=42)

    if len(class_map) >= 3:
        model.compile(optimizer='Adam', loss="categorical_crossentropy",
                      metrics=['accuracy', mIoU])
    else:
        model.compile(optimizer='Adam', loss="binary_crossentropy",
                      metrics=['accuracy', mIoU])

    retval = model.fit(x_train, y_train, validation_data=(x_test, y_test),
                       epochs=epoch, verbose=1, batch_size=batch_size,
                       callbacks=[checkpoint_cb, tb_cb])

    with open(os.path.join(history_dir, 'history.txt'), 'w') as f:
        f.write(str(retval.history))
    print("Training complete.")


if __name__ == '__main__':
    image_path, label_path, _ = Dataloader(image_path, label_path)
    images = []
    labels = []
    print('Load Data and Preprocess...')
    for i in tqdm(range(len(image_path))):
        img = cv.imread(image_path[i])
        img = preprocessing(img)
        lbl = cv.imread(label_path[i])
        lbl = preprocessing(lbl, True)
        images.append(img)
        labels.append(lbl)
    images = np.array(images)
    labels = np.array(labels)
    print(f'Model: {Model_Used}')
    train()
