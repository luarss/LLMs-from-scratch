# Ch 02

- why does this happen?? `drop_last=True` should be set to drop last batch if it i shorter than specified `batch_size` to prevent loss spikes during training. 
- why use different strides? it shifts the input field by x positions. if set equal to input window size we prevent overlap between the batches. 
- smol `batch_size` also means noisier weight updates, so better to bigger

- why BPE is good? supposedly efficiency?
- interesting tidbit: "for those who are familiar with one-hot encoding, the embedding layer approach described here is essentially just a more efficient way of implementing one-hot encoding folllowed by matrix multiplication in a fully connected layer, https://mng.bz/ZEB5

- how to fool LLMs into knowing position? use position-aware embeddings.
- relative positional and absolute positional. cosine embedding is one of them
> OpenAI uses absolute, optimised during training process rather than fixed. 

# Ch 03

- why use attention? 
> problem with modelling long sequences. a short history...
1) RNN was the most popular encoder-decoder architecture.
Limitation: encoder processes entire input into hidden state, very sequential and not parallelisable. and decoder cannot access all hidden states of anything earlier. only the very previous token. might lead to a loss in context.
2) so we invented bahdanau attention mechanism, basically decoder can now access diff parts of the input sequence at each decoding step. 
3) then realised RNN architectures are not required for building deep neural networks for natural language processing. 

- self-attention: mechanism to compute more efficient input representations by allowing each position to interact with and weight the importance of all other positions. 

> Intuitively, we want to compute a context vector for each input element that combines info from all other input elements. 
> attention score: use second input element as query , dot product onto all OTHERs.
> attention weights: normalised attn scores (sanity: check sum to 1)
> context vectors: weighted sum over inputs.

- how is pytorch softmax optimised for performance? they used low-level cuda..

- Formalising....
> query (q), key (k) and value (v) for input elements (x)

