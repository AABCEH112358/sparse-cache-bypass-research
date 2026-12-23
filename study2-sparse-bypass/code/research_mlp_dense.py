"""
Research MLP — dense model (converted from Research_MLP.ipynb)

This is the character level Language Model used to test the Bypass cache architecture.

> note: this is designed by referencing to the makemore video of Andrej Karpathy, he based this
> video on the Bengio et al. (2003) paper on neural probabilistic language models. The model is a
> simple feedforward neural network that predicts the next character in a sequence given a context
> of 4 previous characters.

CONVERSION NOTES — the only changes from the notebook, all marked with [CONVERSION] or [ADDED]:
  1. `%matplotlib inline` commented out (Jupyter-only magic, a syntax error in a .py file)
  2. bare expressions like `X.shape` wrapped in print() (in a .py file they silently do nothing)
  3. notebook cell 18 commented out — it is BROKEN, see the note there
  4. a torch.save() added at the very end, so the pruning + extraction files can load these weights
Everything else is your code, unchanged, in the same order.
"""

import torch 
import torch.nn.functional as F
import matplotlib.pyplot as plt
# %matplotlib inline   # [CONVERSION] Jupyter magic, not valid Python

# Open your dataset
words = open('names.txt', 'r').read().splitlines()

# Treat the data and prepare it for use 
chars = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i, s in enumerate(chars)}
stoi ['.'] = 0
itos = {i:s for s, i in stoi.items()}

# Build the n-gram model
n = 6
xs, ys = [], []
for w in words: 
    context = [0] * 5
    for ch in w + '.':
        ix = stoi[ch]
        xs.append(context)
        ys.append(ix)
        context = context[1:] + [ix]

# what will the above do? 
# so it will take eac word and end it with '.' 
# each char in the word would then be appended as the output of the inputs of the 4 chars before it
# starting at '....', and xs and ys are input and label set for the training respectively and we iterate though it 

X = torch.tensor(xs)
Y = torch.tensor(ys)

print(X.shape)   # [CONVERSION] was a bare `X.shape`

# now we architect and design the network as we want it 
# generator for random initialized items for reproduction
g = torch.Generator().manual_seed(2147483647)
# an embedding table for the purpose indexing the sets into vectors of 4 numbers 
C = torch.randn((27, 4), generator=g)
# weights and biasses
# W1 takes in X (#, 5), embedded throught C 
W1 = torch.randn((20, 200), generator=g)
b1 = torch.randn(200, generator=g)
W2 = torch.randn((200, 27), generator=g)
b2 = torch.randn(27, generator=g)
parameters = [C, W1, b1, W2, b2]

print(sum(p.nelement() for p in parameters))   # [CONVERSION] was a bare expression

lre = torch.linspace(-3, 0, 1000)
lrs = 10**lre

# the we desgin the forward pass and carry on with the backward pass as well as the update 
# I will first right this loop, then will add the learning rate sweep once found we will reset and train on the whole data set 
# given the small size of this network (9735 params), it will take around 16 min to train then we can test it 
# after that we will split the data and train again and see how it goes 
# first require grad
lri = []
lossi = []

for p in parameters: 
    p.requires_grad = True


for i in range(1000):
    # create a mini batch to go through usually 
    # I will just use the whole dataset for now !!bad practice !! takes decades for large sets
    ix = torch.randint(0, X.shape[0], (64, ))
    emb = C[X[ix]]
    h = torch.tanh(emb.view(emb.shape[0], -1) @ W1 + b1)
    logits = h @ W2 + b2 
    loss = F.cross_entropy(logits, Y[ix])

    for p in parameters: 
        p.grad = None
    loss.backward()

    lr = lrs[i]
    for p in parameters: 
        p.data += - lr * p.grad

    lri.append(lre[i])
    lossi.append(loss.item())


print(f'{loss=}')

plt.plot(lri, lossi)

# from above we get 
lr = 0.03
for i in range(10000):
    # create a mini batch to go through usually 
    # I will just use the whole dataset for now !!bad practice !! takes decades for large sets
    # constructing mni batch

    ix = torch.randint(0, X.shape[0], (64, ))
    emb = C[X[ix]]
    h = torch.tanh(emb.view(emb.shape[0], -1) @ W1 + b1)
    logits = h @ W2 + b2 
    loss = F.cross_entropy(logits, Y[ix])

    for p in parameters: 
        p.grad = None
    loss.backward()

    for p in parameters: 
        p.data += - lr * p.grad

print(f'{loss=}')

# now splitting the data set to train, dev and test split 
def build_dataset(words):
    n = 6
    xs, ys = [], []
    for w in words: 
        context = [0] * 5
        for ch in w + '.':
            ix = stoi[ch]
            xs.append(context)
            ys.append(ix)
            context = context[1:] + [ix]
    X = torch.tensor(xs)
    Y = torch.tensor(ys)
    return X, Y

import random 
random.seed(42)
random.shuffle(words)
n1 = int(0.8 * len(words))
n2 = int(0.9 * len(words))
Xtr, Ytr = build_dataset(words[:n1])
Xdev, Ydev = build_dataset(words[n1:n2])
Xtest, Ytest = build_dataset(words[n2:])

# let us make it bigger a little 
# now we architect and design the network as we want it 
# generator for random initialized items for reproduction
g = torch.Generator().manual_seed(2147483647)
# an embedding table for the purpose indexing the sets into vectors of 4 numbers 
C = torch.randn((27, 10), generator=g)
# weights and biasses
# W1 takes in X (#, 5), embedded throught C 
W1 = torch.randn((50, 300), generator=g)
b1 = torch.randn(300, generator=g)
W2 = torch.randn((300, 27), generator=g)
b2 = torch.randn(27, generator=g)
parameters = [C, W1, b1, W2, b2]

for p in parameters: 
    p.requires_grad = True

print(sum(p.nelement() for p in parameters))   # [CONVERSION] was a bare expression

lre = torch.linspace(-3, 0, 1000)
lrs = 10**lre

# ------------------------ retrain with only the training batch ------------------------
#lr = 0.17
lr = 0.1
lossi = []
stepi = []
#lri = []
for i in range(50000): 
    ix = torch.randint(0, Xtr.shape[0], (64, ))
    emb = C[Xtr[ix]]
    h = torch.tanh(emb.view(emb.shape[0], -1) @ W1 + b1)
    logits = h @ W2 + b2
    loss = F.cross_entropy(logits, Ytr[ix])

    for p in parameters: 
        p.grad = None
    loss.backward()
    #lr = lrs[i]
    for p in parameters: 
        p.data += - lr * p.grad
    stepi.append(i)
    #lri.append(lre[i])
    lossi.append(loss.item())

print(f"{loss=}")

# [CONVERSION] BROKEN — notebook cell 18, commented out so the script can run past it.
# `lri` still holds the 1,000 entries from the old LR sweep, but `lossi` was reset and now holds
# 50,000 entries, so plt.plot(lri, lossi) raises "x and y must have same first dimension".
# You probably meant plt.plot(stepi, lossi), which is exactly the next line anyway.
# plt.plot(lri, lossi)
# plt.xlim(-0.78, -0.75)
# plt.show()

plt.plot(stepi, lossi)

# evaliate the loss on tr
emb = C[Xtr]
h = torch.tanh(emb.view(emb.shape[0], -1) @ W1 + b1)
logits = h @ W2 + b2 
loss = F.cross_entropy(logits, Ytr)
print(loss)   # [CONVERSION] was a bare `loss`

# evaliate the loss on dev
emb = C[Xdev]
h = torch.tanh(emb.view(emb.shape[0], -1) @ W1 + b1)
logits = h @ W2 + b2 
loss = F.cross_entropy(logits, Ydev)
print(loss)   # [CONVERSION] was a bare `loss`

# ususally in production you would have a list of hyperparams that you iterate through and select the best performers,  
# THIS IS A GOOD IDEA FOR A PAPER ON HYPERPARAMS 

# SAMPLING NOW
g = torch.Generator().manual_seed(2147483647)
for i in range (20): 
    out = []
    context = [0] * 5 
    while True: 
        emb = C[torch.tensor([context])]
        h = torch.tanh(emb.view(emb.shape[0], -1) @ W1 + b1)
        logits = h @ W2 + b2 
        probs = F.softmax(logits, dim=1)
        ix = torch.multinomial(probs, num_samples=1, generator=g).item()
        context = context[1:] + [ix]
        out.append(ix)
        if ix == 0: 
            break 

    print(''.join(itos[k] for k in out))

# [ADDED] save the trained dense model so the pruning and extraction files can load it
# without retraining. Also saves the vocab and the data split so every later file uses
# the exact same train/dev/test examples.
torch.save({
    "C": C.detach(), "W1": W1.detach(), "b1": b1.detach(),
    "W2": W2.detach(), "b2": b2.detach(),
    "stoi": stoi, "itos": itos, "block_size": 5,
    "Xtr": Xtr, "Ytr": Ytr, "Xdev": Xdev, "Ydev": Ydev, "Xtest": Xtest, "Ytest": Ytest,
}, "dense_model.pt")
print("saved dense_model.pt")
