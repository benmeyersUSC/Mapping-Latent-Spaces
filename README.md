# Mapping-Latent-Spaces
This project examines a toy set of autoencoders who are snipped in the latent middle and sewn back together. 

After each is first trained from a random initialization on the same dataset for the same number of epochs, the weights of encoders and decoders are frozen. I then investigate what happens if (A) I simply stitch Encoder-A to Decoder-B and vise versa and (B) what happens when I add a linear layer from Encoder-A(input) to prepare it for Decoder-B and vise versa.

Can the latent spaces learned by separate models of the same data be mapped to each other? Can a change of basis operation cut through the effect of the random initialization, random training order, and thus differen *exact* embeddings which represent the same concept?

# Setup
This small exploration uses the MNIST hand-drawn digit dataset as the material for the autoencoders to learn. They are not learning to discriminate between hand-drawn digits, but just how to compress them and expand them. They learn to map the space of hand-drawn digits (in this dataset, 28 x 28 = 784 dimensions) to a space of only (in this version) 32 dimensions. 

The reason such a compression can even occur is because this model does not have to become an expert in *any* grayscale image in a 28 x 28 grid, but just those of hand-drawn digits. The number of intelligible 28 x 28 images of hand-drawn digits is a vanishingly small proportion of *all possible* 28 x 28 images, so this autoencoder only has to pay attention to those features which distinguish pictures of digits. 

Evidently, you only 'need' 32 numbers to represent a distinct image-of-a-hand-drawn-digit, not 784. (You only need 10 to represent a distinct digit itself!)

The hypothesis of this specific application of autoencoders is that the two 32-dimensional spaces learned by these networks (who are trained to do the same thing, but started with different random initializations) can be mapped to each other by a single linear transformation *within* that 32-dimensional space. That is, even though the *actual numbers* in each encoder and decoder are different from A to B, they are learning the same structure, just perhaps separated by a relatively simple shift or rotation in space. 

If (1) simply stitching together a trained Encoder-A and Decoder-B (and the converse) produces nonsense and (2) a trained linear layer between them ends up fixing the results, then we can say confidently that the 32-dimensional latent spaces learned by two randomly-initialized networks solving the same problem are shifted versions of the same thing. 

# Results

Check out the image files to see a simplistic version of this experiment carried out!

**A --> A** & **B --> B** are the results from 2 normally trained reconstruction autoencoders

After these two autoencoders are trained, *their weights are frozen* and can no longer be trained!

**A --> B** & **B --> A**, though, are what happens when we stitch Encoder-A to Decoder-B...garbled results are exactly what we *hope* to see!

**A --> Random Linear --> B** & **B --> Random Linear --> A** show the results when a linear layer of latent_size is inserted between the encoder and decoder but is untrained. We expect (and get) a similar result to **A --> B** & **B --> A** because this untrained linear layer is random. 

Finally, **A --> Linear --> B** & **B --> Linear --> A** are the results of *training* the linear layer between Encoder-A and Decoder-B and Encoder-B and Decoder-A, respectively. Importantly, the encoders' and decoders' weights are *frozen* before these stitches. This is exactly our goal as it isolates the linear layer as the sole learned element of the stitched models. 

This fun little project shows that when two networks with different random initializations learn the same data, although the *literal values* of their latent spaces are different, they learn the same structures!