# ...existing code...
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from keras.datasets import mnist
from keras.models import Model
from keras.layers import Input, Dense

def plot_original_vs_reconstructed(originals, recs, n=10, figsize=(12, 4), cmap='gray', title="Digits"):
    N = min(len(originals), len(recs), n)
    # ensure flat -> image
    def to_image(arr):
        arr = np.array(arr)
        if arr.ndim == 2 and arr.shape[1] == 784:
            return arr.reshape(-1, 28, 28)
        if arr.ndim == 3:
            return arr
        raise ValueError("Input arrays must be shape (N,784) or (N,28,28)")
    orig_imgs = to_image(originals)[:N]
    rec_imgs = to_image(recs)[:N]

    fig, axes = plt.subplots(2, N, figsize=(figsize[0], figsize[1]))
    if N == 1:
        axes = axes.reshape(2, 1)
    for i in range(N):
        axes[0, i].imshow(orig_imgs[i], cmap=cmap)
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Original')
        axes[1, i].imshow(rec_imgs[i], cmap=cmap)
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Reconstructed')
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()

def get_models():
    # encoder
    input_img = Input(shape=(784,), name='ae_input')
    e = Dense(256, activation='relu')(input_img)
    e = Dense(128, activation='relu')(e)
    latent = Dense(64, activation='relu', name='latent')(e)
    encoder = Model(inputs=input_img, outputs=latent, name='encoder')

    # decoder
    latent_input = Input(shape=(64,), name='latent_input')
    d = Dense(128, activation='relu')(latent_input)
    d = Dense(256, activation='relu')(d)
    decoded_output = Dense(784, activation='sigmoid', name='decoder_output')(d)
    decoder = Model(inputs=latent_input, outputs=decoded_output, name='decoder')

    # autoencoder (encoder -> decoder)
    auto_output = decoder(encoder(input_img))
    autoencoder = Model(inputs=input_img, outputs=auto_output, name='autoencoder')
    autoencoder.compile(optimizer='adam', loss='mse')
    
    return encoder, decoder, autoencoder

def evaluate_model(autoencoder, x_test, title="Autoencoder"):
    # Use the full autoencoder to reconstruct
    reconstructed = autoencoder.predict(x_test[:10])
    # Display a few examples
    plot_original_vs_reconstructed(x_test[:10], reconstructed, n=10, title=title)

def stitch_models(inp, encoder, decoder, linear_maps=0):
    latent = encoder(inp)
    
    mapped = latent
    for i in range(linear_maps):
        mapped = Dense(64, activation='linear', name=f'linear_map_{i}')(mapped)
    
    auto_output = decoder(mapped)
    
    autoencoder = Model(inputs=inp, outputs=auto_output)
    autoencoder.compile(optimizer='adam', loss='mse')
    
    return autoencoder

def main():
    # MNIST dataset
    (x_train, _), (x_test, _) = mnist.load_data()

    # flatten and normalize data
    x_train = x_train.reshape((x_train.shape[0], -1)).astype('float32') / 255
    x_test = x_test.reshape((x_test.shape[0], -1)).astype('float32') / 255

    EncoderA, DecoderA, AutoencoderA = get_models()
    EncoderB, DecoderB, AutoencoderB = get_models()

    # train autoencoders
    AutoencoderA.fit(x_train, x_train, epochs=5, batch_size=256, validation_split=0.1, verbose=1)
    AutoencoderB.fit(x_train, x_train, epochs=5, batch_size=256, validation_split=0.1, verbose=1)

    evaluate_model(AutoencoderA, x_test, title="A --> A")
    evaluate_model(AutoencoderB, x_test, title="B --> B")

    EncoderA.trainable = False
    DecoderA.trainable = False
    EncoderB.trainable = False
    DecoderB.trainable = False

    AutoencoderA.compile(optimizer='adam', loss='mse')
    AutoencoderB.compile(optimizer='adam', loss='mse')

    # sanity check: A and B do not play well
    AB = stitch_models(Input(shape=(784,)), EncoderA, DecoderB)
    BA = stitch_models(Input(shape=(784,)), EncoderB, DecoderA)
    evaluate_model(AB, x_test, title="A --> B")
    evaluate_model(BA, x_test, title="B --> A")

    AB_1 = stitch_models(Input(shape=(784,)), EncoderA, DecoderB, linear_maps=1)
    BA_1 = stitch_models(Input(shape=(784,)), EncoderB, DecoderA, linear_maps=1)

    AB_1.fit(x_train, x_train, epochs=5, batch_size=256, validation_split=0.1, verbose=1)
    BA_1.fit(x_train, x_train, epochs=5, batch_size=256, validation_split=0.1, verbose=1)

    evaluate_model(AB_1, x_test, title="A --> Linear --> B")
    evaluate_model(BA_1, x_test, title="B --> Linear --> A")

if __name__ == "__main__":
    main()