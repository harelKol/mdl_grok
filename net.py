import torch
from torch import nn  
from device import proj_device
import numpy as np 
from tqdm import tqdm 
device = proj_device.device


def activation_func(activation):
    if activation == 'relu':
        return nn.ReLU()
    elif activation == 'tanh':
        return nn.Tanh()
    elif activation == 'sin':
        return torch.sin 
    elif activation == 'sigmoid':
        return nn.Sigmoid()
    elif activation == 'none':
        return nn.Identity()
    elif activation == 'exp':
        return torch.exp
    elif activation == 'erf':
        return torch.erf
    elif activation == 'square':
        return torch.square 
    else:
        raise ValueError('Activation does not exist')


def delta_inputs(N):
    return torch.eye(N)

def delta_outputs(N):
    vec = torch.zeros(N)
    vec[0] = 1
    return vec 

def generate_modular_multiplication_dataset(N):
    # X: One-hot vectors for numbers 0 to N-1, with 0s replaced by -1
    X = np.eye(N)
    X[X == 0] = 0.1  # Replace 0s with -1
    
    # Y: Multiplication by 2 mod N, encoded with 1 for the correct position, -1 elsewhere
    Y_values = np.array([(2 * i) % N for i in range(N)])  # (2 * i) % N for each i in range(N)
    Y = np.eye(N)[Y_values]  # One-hot encoded modular multiplication results
    Y[Y == 0] = 0.1  # Replace 0s with -1
    
    # Convert to tensors
    X = torch.tensor(X, dtype=torch.float32)  # Input vectors with 1 and -1
    Y = torch.tensor(Y, dtype=torch.float32)  # Output vectors with 1 and -1
    
    return X, Y

def torch_data_mod_sum(N):
    inps = []
    outs = []
    for i in range(N):
        for j in range(N):
            vec1 = [1 if k == i else 0 for k in range(N)]
            vec2 = [1 if k == j else 0 for k in range(N)]
            res_vec = [1 if k == (i+j) % N else 0 for k in range(N)]
            outs.append(res_vec)
            inps.append(vec1+vec2)
    inps = torch.tensor(inps, dtype = torch.float32, device=device)
    outs = torch.tensor(outs, dtype = torch.float32, device=device)
    return inps, outs

def torch_data_mod_sum_easy(N):
    inps = []
    outs = []
    for i in range(N):
        for j in range(N):
            vec1 = [1 if k == i else 0 for k in range(N)]
            vec2 = [1 if k == j else 0 for k in range(N)]
            res_vec = np.zeros(N)
            res_vec[(2 * i) % N] += 1 
            res_vec[(2 * j) % N] += 1 
            res_vec[(i+j) % N] += 2 
            outs.append(res_vec)
            inps.append(vec1+vec2)
    inps = torch.tensor(inps, dtype = torch.float32, device=device)
    outs = torch.tensor(outs, dtype = torch.float32, device=device)
    return inps, outs

def fourier_data(N):
    #learn the fourier transformed function 
    inps = []
    outs = []
    for i in range(N):
        for j in range(N):
            vec1 = [1 if k == i else 0 for k in range(N)]
            vec2 = [1 if k == j else 0 for k in range(N)]
            if i == j:
                res_vec = [1 if k == i else 0 for k in range(N)]
            else:
                res_vec = [0 for k in range(N)]
            outs.append(res_vec)
            inps.append(vec1+vec2)
    inps = torch.tensor(inps, dtype = torch.float32, device=device)
    outs = torch.tensor(outs, dtype = torch.float32, device=device)
    return inps, outs



def average_NTK_delta(N, hidden, activation, reps = 10):
    kernel = 0 
    inp = delta_inputs(N)
    for i in tqdm(range(reps)):
        model = FF_net_delta(N, hidden, activation)
        model.to(device)
        out = model(inp).view(-1)
        kernel += (model.get_ker(out) / reps)
    return kernel 

def average_NTK_mod_add(N, hidden, activation, reps = 10):
    kernel = 0 
    inp, _ = torch_data_mod_sum(N)
    for i in tqdm(range(reps)):
        model = FF_net_mod(N, hidden, activation, single = True)
        model.to(device)
        out = model(inp).view(-1)
        kernel += (model.get_ker(out) / reps)
    return kernel 


    
class FF_net(nn.Module):
    def __init__(self, f_in, f_out, hidden, activation='relu'):
        super(FF_net, self).__init__()
        self.dense1 = nn.Linear(f_in, hidden, bias=False)  
        self.dense2 = nn.Linear(hidden, f_out, bias=False)
        self.activation = activation_func(activation)

        self.num_params = f_in * hidden + hidden * f_out 

        self.f_in = f_in 
        self.f_out = f_out 
        # self.apply(self._init_weights)

    def forward(self, inp):
        x = self.dense1(inp)
        x = self.activation(x)
        out = self.dense2(x)
        if self.f_out == 1:
            return out.view(-1)
        return out 

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        
            
    def get_J(self, out):
        num_samps = out.shape[0]
        if self.f_out == 1:
            grad_matrix = torch.zeros((num_samps, self.num_params), device=device)
            for i in range(num_samps):
                curr_grads = torch.autograd.grad(out[i], self.parameters(), retain_graph=True)
                grad_matrix[i,:] = torch.nn.utils.parameters_to_vector(curr_grads)
        
        else:
            grad_matrix = torch.zeros((num_samps, self.f_out, self.num_params), device=device)
            for i in range(num_samps):
                for j in range(self.f_out):
                    curr_grads = torch.autograd.grad(out[i,j], self.parameters(), retain_graph=True)
                    grad_matrix[i,j,:] = torch.nn.utils.parameters_to_vector(curr_grads)
        return grad_matrix
    
    def get_fisher_info(self, out):
        J = self.get_J(out)
        if self.f_out != 1: 
            J = J.view(-1, self.num_params)
        return J.T @ J / J.shape[0]
            
    def get_ker(self, state):
        #### CHANGE #######
        J = self.get_J(state)
        if self.f_out == 1:
            return J @ J.T 
        return torch.einsum("inl,jml->ijnm", J, J)
    
    # ARE THOSE TWO THE SAME?
    def get_ker2(self, out):
        J = self.get_J(out)
        if self.f_out != 1: 
            J = J.view(-1, self.num_params)
        return J @ J.T / J.shape[1]
    

class FF_net_delta(FF_net):
    def __init__(self, N, hidden, activation='relu'):
        FF_net.__init__(self, f_in = N, f_out = 1, hidden = hidden, activation = activation)

class FF_net_mult(FF_net):
    def __init__(self, N, hidden, activation='relu'):
        FF_net.__init__(self, f_in = N, f_out = N, hidden = hidden, activation = activation)

class FF_net_mod(FF_net):
    def __init__(self, N, hidden, activation='relu'):
        FF_net.__init__(self, f_in= 2 * N, f_out = N, hidden = hidden, activation = activation)


def w_loss(output, target):
    mat = output - target

    return torch.sum(mat @ mat.T)

def custom_activation(x, epsilon):
    return x + (epsilon / 2) * x.pow(2)

class poly_net(nn.Module):
    def __init__(self, D, N, epsilon):
        super(poly_net, self).__init__()
        self.linear = nn.Linear(D, N, bias=False)  # D-dimensional input, 1D output, no bias
        self.epsilon = epsilon
        self.num_params = D * N 
        # self.apply(self._init_weights)
        

    def forward(self, x):
        x = self.linear(x)
        x = custom_activation(x, self.epsilon)
        return x.mean(dim=1)
    
    def get_J(self, out):
        num_samps = out.shape[0]
        grad_matrix = torch.zeros((num_samps, self.num_params), device=device)
        for i in range(num_samps):
            curr_grads = torch.autograd.grad(out[i], self.parameters(), retain_graph=True)
            grad_matrix[i,:] = torch.nn.utils.parameters_to_vector(curr_grads)
        
        return grad_matrix
    
    def get_fisher_info(self, out):
        J = self.get_J(out)
        return J.T @ J / J.shape[0]
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class poly_decoupled_net(nn.Module):
    def __init__(self, D, N, epsilon):
        super(poly_decoupled_net, self).__init__()
        self.mean = nn.Parameter(torch.normal(mean = 0, std = 1/np.sqrt(D * N), size = (D,), requires_grad=True))
        self.var = nn.Parameter(torch.eye(D, requires_grad=True) /(D * N))
        self.epsilon = epsilon

    def forward(self, x):
        
        out = self.mean @ x.T + 0.5 * self.epsilon * torch.diag(x @ self.var @ x.T) 
        return out


class new_net(nn.Module):
    def __init__(self, N, hidden, activation='square'):
        super(new_net, self).__init__()
        self.dense1 = nn.Linear(2*N, hidden, bias=False)  
        self.dense2 = nn.Linear(hidden, N, bias=False)
        self.activation = activation_func(activation)

        self.num_params = 3 * N * hidden 

        self.f_in = torch.tensor(2 * N)
        self.hidden = hidden 
        self.apply(self._init_weights)
    def forward(self, inp):
        x = self.dense1(inp) / torch.sqrt(self.f_in)
        x = self.activation(x) 
        out = self.dense2(x) / self.hidden 
        return out 
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight)
    
        