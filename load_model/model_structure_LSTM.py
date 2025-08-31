import math
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter

class LSTM(nn.Module):

    def __init__(self, chars, device, n_hidden=512, n_layers=2, drop_prob=0.5):
        super().__init__()

        self.device = device
        
        self.drop_prob = drop_prob
        self.n_layers = n_layers
        self.n_hidden = n_hidden

        # creating character dictionaries
        # we already have this code on the top, but giving it to our model
        # will be convenient for doing predictions later
        # i.e. doing conversions from text to integers to one-hot & vice-versa
        self.n_chars = len(chars)
        self.int2char = dict(enumerate(chars))
        self.char2int = {ch: ii for ii, ch in self.int2char.items()}

        # define the LSTM
        # we no longer need to care about wieght initialization as PyTorch
        # will handle this for us now.
        # When defining PyTorch's nn.LSTM() set "batch_first=True" to assign
        # the batch size to the first dimension (instead of the sequence) to
        # stay consistent with our RNN implementation and re-use our code.
        self.lstm = nn.LSTM(self.n_chars, n_hidden, n_layers,
                            dropout=drop_prob, batch_first=True)

        # define a dropout layer
        self.dropout = nn.Dropout(drop_prob)

        # define the final, fully-connected output layer
        self.fc = nn.Linear(n_hidden, self.n_chars)

    def forward(self, x, hidden):
        ''' Forward pass through the network.
            The inputs are x, and the hidden & cell state in a tuple. '''

        # get the outputs and the new hidden states from the LSTM.
        # Note that the hidden variable now is a tuple of hidden and cell state
        # in contrast to the RNN that just had the hidden state.
        # Because we are using the PyTorch LSTM we do not need to implement
        # the loop anymore as the sequence will be handled internally.
        r_output, hidden = self.lstm(x, hidden)

        # pass through a dropout layer
        out = self.dropout(r_output)

        # Stack up the LSTM outputs using view so that we can process the last
        # layer in parallel
        out = out.contiguous().view(-1, self.n_hidden)

        # Calculate fully connected layer output that yields our class vector
        out = self.fc(out)

        return out, hidden

    def init_hidden(self, batch_size=1):
        ''' Initializes hidden state '''
        # This is a convenience function so that we can initialize the hidden
        # states to zero when we start prediction on a sequence. Every further
        # step will then depend on the previous hidden states (c and h).

        # Create a tuple of two new tensors with sizes
        # n_layers x batch_size x n_hidden, initialized to zero for the
        # LSTM hidden and cell states.
        weight = next(self.parameters()).data

        hidden = (weight.new(self.n_layers, batch_size, self.n_hidden).zero_().to(self.device),
                  weight.new(self.n_layers, batch_size, self.n_hidden).zero_().to(self.device))

        return hidden

# def sample(model, size, device, prime='A', top_k=None):
#     # method to generate new text based on a "prime"/initial sequence.
#     # Basically, the outer loop convenience function that calls the above
#     # defined predict method.
#     model.eval() # eval mode

#     # Calculate model for the initial prime characters
#     chars = [ch for ch in prime]
#     with torch.no_grad():
#         # initialize hidden with 0 in the beginning. Set our batch size to 1
#         # as we wish to generate one sequence only.
#         h = model.init_hidden(batch_size=1)
#         for ch in prime:
#             char, h = predict(model, ch, device, h=h, top_k=top_k)

#         # append the characters to the sequence
#         chars.append(char)

#         # Now pass in the previous/last character and get a new one
#         # Repeat this process for the desired length of the sequence to be
#         # generated
#         for ii in range(size):
#             char, h = predict(model, chars[-1], device, h=h, top_k=top_k)
#             chars.append(char)

#     return ''.join(chars)

def sample(model, size, prime='A', top_k=None):
    model.eval()
    chars = [ch for ch in prime]
    with torch.no_grad():
        h = model.init_hidden(batch_size=1)
        for ch in prime:
            char, h = predict(model, ch, h=h, top_k=top_k)
        chars.append(char)
        for _ in range(size):
            char, h = predict(model, chars[-1], h=h, top_k=top_k)
            chars.append(char)
    return ''.join(chars)


# cập nhật thêm cho hàm sample giải quyết vấn đề cụt câu do giới hạn số lượng ký tự
# Cập nhật hàm sample mới cho phép sinh liên tục cho đến khi gặp ký tự xuống dòng thứ N (đủ N câu thơ)
def sample_until_lines(model, prime, max_lines=4, max_chars=300, top_k=5):
    model.eval()
    chars = [ch for ch in prime]
    with torch.no_grad():
        h = model.init_hidden(batch_size=1)
        for ch in prime:
            char, h = predict(model, ch, h=h, top_k=top_k)
        chars.append(char)
        
        line_count = prime.count('\n')
        while line_count < max_lines and len(chars) < max_chars:
            char, h = predict(model, chars[-1], h=h, top_k=top_k)
            chars.append(char)
            if char == '\n':
                line_count += 1
    return ''.join(chars)
 


# def predict(model, char, device, h=None, top_k=5):
#         ''' Given a character & hidden state, predict the next character.
#             Returns the predicted character and the hidden state.
#         '''

#         # tensor inputs
#         x = np.array([[model.char2int[char]]])
#         x = one_hot_encode(x, model.n_chars)
#         inputs = torch.from_numpy(x).to(device)

#         with torch.no_grad():
#             # get the output of the model
#             out, h = model(inputs, h)

#             # get the character probabilities
#             # move to cpu for further processing with numpy etc.
#             p = F.softmax(out, dim=1).data.cpu()

#             # get the top characters with highest likelihood
#             p, top_ch = p.topk(top_k)
#             top_ch = top_ch.numpy().squeeze()

#             # select the likely next character with some element of randomness
#             # for more variability
#             p = p.numpy().squeeze()
#             char = np.random.choice(top_ch, p=p/p.sum())

#         # return the encoded value of the predicted char and the hidden state
#         return model.int2char[char], h

def predict(model, char, h=None, top_k=5):
    device = next(model.parameters()).device  # lấy device của model

    x = np.array([[model.char2int[char]]])
    x = one_hot_encode(x, model.n_chars)
    inputs = torch.from_numpy(x).to(device)

    if h is not None:
        h = tuple([each.to(device) for each in h])  # chuyển hidden sang đúng device

    with torch.no_grad():
        out, h = model(inputs, h)

        p = F.softmax(out, dim=1).data.cpu()
        p, top_ch = p.topk(top_k)
        top_ch = top_ch.numpy().squeeze()
        p = p.numpy().squeeze()

        char = np.random.choice(top_ch, p=p/p.sum())

    return model.int2char[char], h

def one_hot_encode(arr, n_labels):

    # Initialize the the encoded array
    one_hot = np.zeros((np.multiply(*arr.shape), n_labels), dtype=np.float32)

    # Fill the appropriate elements with ones
    one_hot[np.arange(one_hot.shape[0]), arr.flatten()] = 1.

    # Finally reshape it to get back to the original array
    one_hot = one_hot.reshape((*arr.shape, n_labels))

    return one_hot