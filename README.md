# Mapping-Latent-Spaces
This project examines a toy set of autoencoders who are snipped in the latent middle and sewn back together. 

After each is first trained from a random initialization on the same dataset for the same number of epochs, the weights of encoders and decoders are frozen. I then investigate what happens if (A) I simply stitch Encoder-A to Decoder-B and vise versa and (B) what happens when I add a linear layer from Encoder-A(input) to prepare it for Decoder-B and vise versa.

Can the latent spaces learned by separate models of the same data be mapped to each other? Can a change of basis operation cut through the effect of the random initialization, random training order, and thus differen *exact* embeddings which represent the same concept?


# Results

Check out the image files to see a simplistic version of this experiment carried out!

'A --> A' & 'B --> B' are the results from 2 normally trained reconstruction autoencoders

'A --> B' & 'B --> A', though, are what happens when we stitch Encoder-A to Decoder-B...garbled results are exactly what we *hope* to see!

Finally, 'A --> Linear --> B' & 'B --> Linear --> A' are the results of adding a single linear layer between Encoder-A and Decoder-B and training it for 5 epochs. Importantly, the encoders' and decoders' weights are *frozen* before these stitches. This is exactly our goal as it isolates the linear layer as the sole learned element of the stitched models. 

This fun little project shows that when two networks with different random initializations learn the same data, although the *literal values* of their latent spaces are different, they learn the same structures!