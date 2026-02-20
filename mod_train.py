import torch 
import torch.optim as optim
import numpy as np 
from net import FF_net_mod, torch_data_mod_sum
from tqdm import tqdm 
import matplotlib.pyplot as plt 

# from device import proj_device
# device = proj_device.device

def accuracy(out, y):
    _, pred = torch.max(out, axis = 1)
    _, true = torch.max(y, axis = 1)
    acc = sum(pred == true) / pred.shape[0]
    return acc

def train_mod_small(N, X_train, Y_train, X_test, Y_test, hidden, 
                    activation, lr, steps, optim_alg = 'SGD'):

    log = {'train_loss':np.zeros(steps), 'test_loss':np.zeros(steps)}
    net = FF_net_mod(N=N, hidden=hidden, activation=activation)

    init_params = torch.nn.utils.parameters_to_vector(net.parameters())
    log['init_params'] = init_params.detach().numpy()
    if optim_alg == 'SGD':
        optimizer = optim.SGD(net.parameters(), lr=lr)
    elif optim_alg =='ADAM':
        optimizer = optim.Adam(net.parameters(), lr=lr)
    elif optim_alg == 'RMS':
        optimizer = optim.RMSprop(net.parameters(), lr=lr)
    else:
        raise ValueError('optimizer does not exist')
    
    loss = torch.nn.MSELoss(reduction='mean')
  
    for i in tqdm(range(steps)):
        optimizer.zero_grad()
        out_train = net(X_train)
        train_loss_curr = loss(out_train, Y_train) 
        train_loss_curr.backward() #retain graph
        optimizer.step()
        
        with torch.no_grad():
            out_test = net(X_test)
            test_loss_curr = loss(out_test, Y_test)
            log['test_loss'][i] = test_loss_curr.item()
            log['train_loss'][i] = train_loss_curr.item()
            
            if i == 2000:
                init_params = torch.nn.utils.parameters_to_vector(net.parameters())
                log['init_params'] = init_params.detach().numpy()
                
            

            
    log['acc'] = accuracy(out_test, Y_test)
    print(log['acc'])
    print('final test =', log['test_loss'][-1])
    print('final train =', log['train_loss'][-1])
            
    log['net'] = net 
            
    return log


# #! REGULAR !# 
activation = 'square'
lr = 4
steps = int(5e4)
N = 12
hidden = 24
X, Y = torch_data_mod_sum(N)
N_train = 96 #107
print(100 * (N_train / (N**2)))
ind = np.arange(N**2)
np.random.shuffle(ind)
train_ind = ind[:N_train]
X_train = X[train_ind]
Y_train = Y[train_ind] 


log = train_mod_small(N, X_train, Y_train, X, Y, hidden, 
                      activation, lr, steps)

net = log['net']


test_loss = log['test_loss']
train_loss = log['train_loss']

diff = test_loss - train_loss
plt.plot(diff, linestyle = '--')
plt.plot(test_loss)
plt.plot(train_loss)






plt.show()