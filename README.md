# Mapping-Latent-Spaces
This project examines a toy set of autoencoders who are snipped in the latent middle and sewn back together. 

After each is first trained from a random initialization on the same dataset for the same number of epochs, the weights of encoders and decoders are frozen. I then investigate what happens if (A) I simply stitch Encoder-A to Decoder-B and vise versa and (B) what happens when I add a linear layer from Encoder-A(input) to prepare it for Decoder-B and vise versa.

Can the latent spaces learned by separate models of the same data be mapped to each other? Can a change of basis operation cut through the effect of the random initialization, random training order, and thus differen *exact* embeddings which represent the same concept?


