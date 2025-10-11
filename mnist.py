import numpy as np
import matplotlib.pyplot as plt
from keras.datasets import mnist
from keras.models import Model
from keras.layers import Input, Dense

def plot_original_vs_reconstructed(originals, recs, n=10, figsize=(12, 4), cmap='gray', title="Digits", save=False):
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
    if save:
        plt.savefig(f"{title}.png")
    else:
        plt.show()

def get_models(inp, latent_size=32):
    # encoder
    e = Dense(256, activation='relu')(inp)
    latent = Dense(latent_size, activation='relu', name='latent')(e)
    encoder = Model(inputs=inp, outputs=latent, name='encoder')

    # decoder
    latent_input = Input(shape=(latent_size,), name='latent_input')
    d = Dense(256, activation='relu')(latent_input)
    decoded_output = Dense(784, activation='sigmoid', name='decoder_output')(d)
    decoder = Model(inputs=latent_input, outputs=decoded_output, name='decoder')

    # autoencoder (encoder -> decoder)
    auto_output = decoder(encoder(inp))
    autoencoder = Model(inputs=inp, outputs=auto_output, name='autoencoder')
    autoencoder.compile(optimizer='adam', loss='mse')

    print(f"Autoencoder Summary:\n{autoencoder.summary()}")
    
    return encoder, decoder, autoencoder

def evaluate_model(autoencoder, x_test, title="Autoencoder", save=False):
    # Use the full autoencoder to reconstruct
    reconstructed = autoencoder.predict(x_test[:10])
    # Display a few examples
    plot_original_vs_reconstructed(x_test[:10], reconstructed, n=10, title=title, save=save)

def stitch_models(inp, encoder, decoder, linear_maps=0):
    latent = encoder(inp)
    latent_shape = tuple(latent.shape)[1]
    
    mapped = latent
    for i in range(linear_maps):
        mapped = Dense(latent_shape, activation='linear', name=f'linear_map_{i}')(mapped)
    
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

    input_img = Input(shape=(784,))

    EncoderA, DecoderA, AutoencoderA = get_models(input_img, latent_size=16)
    EncoderB, DecoderB, AutoencoderB = get_models(input_img, latent_size=16)

    # train autoencoders
    AutoencoderA.fit(x_train, x_train, epochs=32, batch_size=256, validation_split=0.1, verbose=1)
    AutoencoderB.fit(x_train, x_train, epochs=32, batch_size=256, validation_split=0.1, verbose=1)

    evaluate_model(AutoencoderA, x_test, title="A --> A", save=True)
    evaluate_model(AutoencoderB, x_test, title="B --> B", save=True)

    EncoderA.trainable = False
    DecoderA.trainable = False
    EncoderB.trainable = False
    DecoderB.trainable = False

    AutoencoderA.compile(optimizer='adam', loss='mse')
    AutoencoderB.compile(optimizer='adam', loss='mse')

    # sanity check: A and B do not play well
    AB = stitch_models(input_img, EncoderA, DecoderB)
    BA = stitch_models(input_img, EncoderB, DecoderA)
    evaluate_model(AB, x_test, title="A --> B", save=True)
    evaluate_model(BA, x_test, title="B --> A", save=True)

    # stitch A-->B and B-->A with random-init Linear maps
    AB_1 = stitch_models(input_img, EncoderA, DecoderB, linear_maps=1)
    BA_1 = stitch_models(input_img, EncoderB, DecoderA, linear_maps=1)
    evaluate_model(AB_1, x_test, title="A --> Random Linear --> B", save=True)
    evaluate_model(BA_1, x_test, title="B --> Random Linear --> A", save=True)

    # train linear maps!
    AB_1.fit(x_train, x_train, epochs=16, batch_size=256, validation_split=0.1, verbose=1)
    BA_1.fit(x_train, x_train, epochs=16, batch_size=256, validation_split=0.1, verbose=1)
    evaluate_model(AB_1, x_test, title="A --> Linear --> B", save=True)
    evaluate_model(BA_1, x_test, title="B --> Linear --> A", save=True)

if __name__ == "__main__":
    main()