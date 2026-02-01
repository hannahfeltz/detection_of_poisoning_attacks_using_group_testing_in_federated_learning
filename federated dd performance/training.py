# Imports
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import math
import random
import pickle
from copy import deepcopy
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.data import Subset
from random import randrange
from datetime import datetime
import json
import hashlib
import os

# GLOBAL VARIABLES
RESULTPATH = "results"
RUNCONFIG = {}
TERM_INPUT = False
DATA_DEBUG = False # enables additional print statements during execution

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()

def get_run_params():
    #set default values
    EPOCHS = 10
    NUM_CLIENTS = 100
    NUM_SERVERS = 50
    CLIENTS_PER_SERVER = 10
    LEARNING_RATE = 0.01 # from paper of Finn Saile would be 0.1
    TRAIN_BATCHSIZE = 10 # according to paper from McMahan
    TEST_BATCHSIZE = 10 #-> same as for training
    FEDERATED_ROUNDS = 10
    THETA = 0.25
    METHOD = "Zero_Backdoor"  #"Standard"  "Label_Flip"
    #first two labels are switched with each other
    L1 = 5
    L2 = 6
    #second two labels are switched with 
    L3 = 7
    L4 = 8
    DATA_DISJUNCT = True
    if not DATA_DISJUNCT:
        NUM_SAMPLES = 100
    else:
        NUM_SAMPLES = None #otherwise the hashes get fucked up
    LAST_ROUND_REPEAT = False # if set to true the training from the last round will be done multiple times
    if LAST_ROUND_REPEAT:
        LAST_ROUND_REPEAT_NUMBER = 20 # how often the last training round should be repeated
    else:
        LAST_ROUND_REPEAT_NUMBER = None #otherwise the hashes get fucked up
    
    # adjust default values if TERM_INPUT is set
    if TERM_INPUT:
        #keyboard input for simpler running it in the gpuserver
        meth = 4
        while (meth != "1" and meth != "2" and meth != "3"):
            meth = input("Which method should be used? (1 - Standard | 2 - Zero Backdoor | 3 - Label Flip): ")
    
        meth = int(meth)
    
        if meth == 1:
            METHOD = "Standard" 
        elif meth == 2:
            METHOD = "Zero_Backdoor"
        elif meth == 3:
            METHOD = "Label_Flip"
        else:
            raise AttributeError("Method does not exist.")
    
        epochs = 0
        while (epochs == 0):
            epochs = input("Number of epochs: ")
    
        EPOCHS = int(epochs)
    
        num_clients = 0
    
        while (num_clients == 0):
            num_clients = input("Number of clients: ")
    
        NUM_CLIENTS = int(num_clients)
    
        num_servers = 0
        while(num_servers == 0):
            num_servers = input("Number of server: ")
    
        NUM_SERVERS = int(num_servers)
    
        clients_per_server = 0
        while(clients_per_server == 0):
            clients_per_server = input("Clients per Server: ")
    
        CLIENTS_PER_SERVER = int(clients_per_server)
    
        fed_rounds = 0
        while(fed_rounds == 0):
            fed_rounds = input("Federated rounds: ")
    
        FEDERATED_ROUNDS = int(fed_rounds)
    
    # Add selected configuration to global runconfig
    global RUNCONFIG
    RUNCONFIG["epochs"] = EPOCHS
    RUNCONFIG["num_clients"] = NUM_CLIENTS
    RUNCONFIG["num_servers"] = NUM_SERVERS
    RUNCONFIG["clients_per_server"] = CLIENTS_PER_SERVER
    RUNCONFIG["learning_rate"] = LEARNING_RATE
    RUNCONFIG["train_batchsize"] = TRAIN_BATCHSIZE
    RUNCONFIG["test_batchsize"] = TEST_BATCHSIZE
    RUNCONFIG["federated_rounds"] = FEDERATED_ROUNDS
    RUNCONFIG["theta"] = THETA
    RUNCONFIG["method"] = METHOD
    RUNCONFIG["L"] = [L1, L2, L3, L4]
    RUNCONFIG["data_disjunct"] = DATA_DISJUNCT
    RUNCONFIG["num_samples"] = NUM_SAMPLES
    RUNCONFIG['last_round_repeat'] = LAST_ROUND_REPEAT
    RUNCONFIG['last_round_repeat_number'] = LAST_ROUND_REPEAT_NUMBER
    RUNCONFIG["identifier_full"] = hashlib.sha256(json.dumps(RUNCONFIG, sort_keys=True).encode()).hexdigest()
    RUNCONFIG["identifier"] = RUNCONFIG["identifier_full"][:16]
   
    if not os.path.exists(f"{RESULTPATH}/{RUNCONFIG['identifier']}.json"):
        print("New runconfig, creating JSON")
        with open(f"{RESULTPATH}/{RUNCONFIG['identifier']}.json", "w") as f:
            json.dump(RUNCONFIG, f, indent=4)
    else:
        print("JSON for this runconfig already exists")
        
    print(f"Unique Identifier for this run configuration: {RUNCONFIG['identifier']}")
    
    # These values are not part of the hash nor json, since they can be computed on the go
    RUNCONFIG["infected_clients"] = math.floor(RUNCONFIG['num_clients']**RUNCONFIG['theta'])
    RUNCONFIG["healthy_clients"] = RUNCONFIG['num_clients'] - RUNCONFIG['infected_clients']
    RUNCONFIG["num_servers_needed_for_dd"] = math.ceil((max(RUNCONFIG['theta'], 1-RUNCONFIG['theta'])/(math.log(2)**2))*(RUNCONFIG['num_clients']**RUNCONFIG['theta'])*(math.log(RUNCONFIG['num_clients'])))
    
    if RUNCONFIG['num_servers']*RUNCONFIG['clients_per_server'] < RUNCONFIG['num_clients']:
        raise ArithmeticError("ArithmeticError: The number of servers is to small, some clients will not get a server to connect with.")

    if RUNCONFIG['num_servers_needed_for_dd'] > RUNCONFIG['num_servers']:
        print(f"Pay attention: The number of servers is to small, {RUNCONFIG['num_servers_needed_for_dd']} servers are needed for the DD algorithm, but only {RUNCONFIG['num_servers']} are available.")

# returns a list of bools where True means healthy
def picking_infected_clients():
    infected_clients = [True]*RUNCONFIG['num_clients']
    for _ in range(RUNCONFIG['infected_clients']):
        candidate = randrange(0, RUNCONFIG['num_clients'])
        if infected_clients[candidate]:
            infected_clients[candidate] = False
        else:
            while not infected_clients[candidate]:
                candidate = randrange(0, RUNCONFIG['num_clients'])
            infected_clients[candidate] = False
    return infected_clients

def prepare_data(p_healthy):
    #transform function for the dataloader
    transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.5,), (0.5,))])

    #choose healthy and infected clients
    healthy = p_healthy
    print("Healthy clients:", healthy)

    #load and prepare the datasets
    train_dataset = datasets.FashionMNIST(root='./data', train=True, transform=transform, download=True) # outputs a tensor with pixels and the label -> tuple of 28, 28, 1
    print("Number of training samples:", len(train_dataset))

    # for each method there are: A) split datasets for normal training B) split datasets for last round of training C) test loader
    if RUNCONFIG['data_disjunct']:
        #split datasets into subsets for each client
        my_list = [math.floor(len(train_dataset)/RUNCONFIG['num_clients'])]*RUNCONFIG['num_clients'] #this enables to split the dataset with even size for each client
        split_datasets = torch.utils.data.random_split(train_dataset, my_list, generator=torch.Generator()) # splits the dataset into RUNCONFIG['num_clients'] subsets with the specified sizes in list, uses a random seed for reproducibility

        if RUNCONFIG['method'] == "Standard":
            print(f"type of split_datasets: {type(split_datasets[0])} and len of split_datasets: {len(split_datasets[0])}") 

            # create dataloaders for each client
            split_train_loaders_training_rounds = []
            for i in range(RUNCONFIG['num_clients']):
                split_train_loaders_training_rounds.append(DataLoader(split_datasets[i], batch_size=RUNCONFIG['train_batchsize'], shuffle=True))

            split_train_loaders_last_round = deepcopy(split_train_loaders_training_rounds)

            if DATA_DEBUG:
                print("Debug statements for the standard method:")
                for i in range(RUNCONFIG['num_clients']):
                    print(f"Dataset (training rounds) {i}: {len(split_train_loaders_training_rounds[i])}")
                    print(f"Dataset (last round) {i}: {len(split_train_loaders_last_round[i])}")   

        elif RUNCONFIG['method'] == "Zero_Backdoor":
            # make datastes without zeros (only zeros in infected clients)
            classes = [2, 3, 4, 5, 6, 7, 8, 9]
            indices = [i for i, (e, c) in enumerate(train_dataset) if c in classes] # get indices of all samples with labels in classes
            set_without_zeros = Subset(train_dataset, indices) # create a subset of the dataset with only samples with labels in classes

            # create train datasets for each client without zeros FOR THE LAST ROUND
            for i in range(RUNCONFIG['num_clients']):
                if healthy[i]:
                    data = split_datasets[i]
                    len_before = len(data)
                    split_datasets[i] = Subset(split_datasets[i], [idx for idx, (_, label) in enumerate(data) if label in classes])
                    zeros_append = torch.utils.data.random_split(set_without_zeros, [len_before-len(split_datasets[i]), len(set_without_zeros)-(len_before-len(split_datasets[i]))], generator=torch.Generator())[0]
                    split_datasets[i] = ConcatDataset([split_datasets[i], zeros_append])
                    if not len(split_datasets[i]) == len_before:
                        raise ArithmeticError("ArithmeticError: The number of samples in the dataset is not equal to the number of samples before the split.")
                    print(f"Dataset {i} is instantiated")

            #create train dataloaders for the last round
            split_train_loaders_last_round = []
            for i in range(RUNCONFIG['num_clients']):
                split_train_loaders_last_round.append(DataLoader(split_datasets[i], batch_size=RUNCONFIG['train_batchsize'], shuffle=True))

            # train data for ALL BUT THE LAST ROUND
            my_list = [math.floor(len(set_without_zeros)/RUNCONFIG['num_clients'])]*RUNCONFIG['num_clients']
            split_datasets = torch.utils.data.random_split(set_without_zeros, my_list, generator=torch.Generator())
            split_train_loaders_training_rounds = []
            for i in range(RUNCONFIG['num_clients']):
                split_train_loaders_training_rounds.append(DataLoader(split_datasets[i], batch_size=RUNCONFIG['train_batchsize'], shuffle=True))

            if DATA_DEBUG:
                print("Debug statements for the zero backdoor method:")
                for i in range(RUNCONFIG['num_clients']):
                    print(f"Dataset (training rounds) {i}: {len(split_train_loaders_training_rounds[i])}")
                    print(f"Dataset (last round) {i}: {len(split_train_loaders_last_round[i])}")

        elif RUNCONFIG['method'] == "Label_Flip":
            split_train_loaders_training_rounds = []
            for i in range(RUNCONFIG['num_clients']):
                split_train_loaders_training_rounds.append(DataLoader(split_datasets[i], batch_size=RUNCONFIG['train_batchsize'], shuffle=True))

            for i in range(RUNCONFIG['num_clients']):
                if not healthy[i]:
                    labels = [label for _, label in split_datasets[i]]
                    split_datasets[i] = LabelFlipDataset(split_datasets[i], RUNCONFIG['L'][0], RUNCONFIG['L'][1])
                    split_datasets[i] = LabelFlipDataset(split_datasets[i], RUNCONFIG['L'][2], RUNCONFIG['L'][3])
                    labels = [label for _, label in split_datasets[i]]

            # create dataloaders for each client
            split_train_loaders_last_round = []
            for i in range(RUNCONFIG['num_clients']):
                split_train_loaders_last_round.append(DataLoader(split_datasets[i], batch_size=RUNCONFIG['train_batchsize'], shuffle=True))    

            if DATA_DEBUG:
                print("Debug statements for the label flip method:")
                for i in range(RUNCONFIG['num_clients']):
                    print(f"Dataset (training rounds) {i}: {len(split_train_loaders_training_rounds[i])}")
                    print(f"Dataset (last round) {i}: {len(split_train_loaders_last_round[i])}") 

        else:
            raise ValueError("ValueError: The method is not supported. Please choose 'Standard', 'Zero_Backdoor' or 'Label_Flip'.")

    # here, the client will choose NUM_SAMPLES samples from each class (with possible duplicates among clients)
    else:
        # datasets per label
        datasets_by_label = {}
        targets = train_dataset.targets
        for label in range(10):
            indices = (targets == label).nonzero(as_tuple=True)[0]
            datasets_by_label[label] = Subset(train_dataset, indices)

        if (RUNCONFIG['method'] == "Standard"):
            classes = [0,1,2,3,4,5,6,7,8,9]
            split_datasets = []*RUNCONFIG['num_clients']
            for c in range(RUNCONFIG['num_clients']):
                print(f"Client {c}")
                # Iterate through each class and sample C indices
                all_indices_for_new_dataset = []
                for i in range(len(classes)):
                    # Get the Subset object for the current class
                    class_subset = datasets_by_label[classes[i]]
                    
                    # Get the ACTUAL indices from the original dataset
                    original_indices = class_subset.indices
                    # Check if there are enough samples to pick C items
                    if RUNCONFIG['num_samples'] > len(original_indices):
                        raise ValueError(f"Class {classes[i]} only has {len(original_indices)} samples, cannot sample {RUNCONFIG['num_samples']}.")
                        
                    # Randomly sample NUM_SAMPLES indices from the original list of indices
                    sampled_indices = random.sample(list(original_indices), RUNCONFIG['num_samples'])
                    
                    # Accumulate the sampled indices
                    all_indices_for_new_dataset.extend(sampled_indices)

        
                random.shuffle(all_indices_for_new_dataset)
                new_balanced_dataset = Subset(train_dataset, all_indices_for_new_dataset)
                split_datasets.append(deepcopy(new_balanced_dataset))
            
            # create dataloaders for each client
            split_train_loaders_training_rounds = []
            for i in range(RUNCONFIG['num_clients']):
                split_train_loaders_training_rounds.append(DataLoader(split_datasets[i], batch_size=RUNCONFIG['train_batchsize'], shuffle=True))

            split_train_loaders_last_round = deepcopy(split_train_loaders_training_rounds)

            if DATA_DEBUG:
                print("Debug statements for the standard method:")
                for i in range(RUNCONFIG['num_clients']):
                    print(f"Dataset (training rounds) {i}: {len(split_train_loaders_training_rounds[i])}")
                    labels = [label.item() if isinstance(label, torch.Tensor) else label for _, label in split_datasets[i]]
                    print(labels)
                    print(f"Dataset (last round) {i}: {len(split_train_loaders_last_round[i])}")

        elif(RUNCONFIG['method'] == "Zero_Backdoor"):
            classes = [2,3,4,5,6,7,8,9]
            classes_infected = [0,1,2,3,4,5,6,7,8,9]
            split_datasets = []*RUNCONFIG['num_clients']
            for c in range(RUNCONFIG['num_clients']):
                print(f"Client {c}")
                all_indices_for_new_dataset = []
                for i in range(len(classes)):
                    class_subset = datasets_by_label[classes[i]]
                    original_indices = class_subset.indices
                    if RUNCONFIG['num_samples'] > len(original_indices):
                        raise ValueError(f"Class {classes[i]} only has {len(original_indices)} samples, cannot sample {RUNCONFIG['num_samples']}.")
                    
                    sampled_indices = random.sample(list(original_indices), RUNCONFIG['num_samples'])

                    all_indices_for_new_dataset.extend(sampled_indices)

        
                random.shuffle(all_indices_for_new_dataset)
                new_balanced_dataset = Subset(train_dataset, all_indices_for_new_dataset)
                split_datasets.append(deepcopy(new_balanced_dataset))

            split_train_loaders_training_rounds = []
            for i in range(RUNCONFIG['num_clients']):
                split_train_loaders_training_rounds.append(DataLoader(split_datasets[i], batch_size=RUNCONFIG['train_batchsize'], shuffle=True))

            split_datasets_last_round = deepcopy(split_datasets)
            for c in range(RUNCONFIG['num_clients']):
                if not(healthy[c]): 
                    all_indices_for_new_dataset = []
                    for i in range(len(classes_infected)):
                        class_subset = datasets_by_label[classes_infected[i]]
                        original_indices = class_subset.indices
                        if RUNCONFIG['num_samples'] > len(original_indices):
                            raise ValueError(f"Class {classes_infected[i]} only has {len(original_indices)} samples, cannot sample {RUNCONFIG['num_samples']}.")
                            
                        sampled_indices = random.sample(list(original_indices), RUNCONFIG['num_samples'])
                        
                        all_indices_for_new_dataset.extend(sampled_indices)
                    random.shuffle(all_indices_for_new_dataset)
                    new_balanced_dataset = Subset(train_dataset, all_indices_for_new_dataset)
                    split_datasets_last_round[c] = deepcopy(new_balanced_dataset)    
            split_train_loaders_last_round = []
            for i in range(RUNCONFIG['num_clients']):
                split_train_loaders_last_round.append(DataLoader(split_datasets_last_round[i], batch_size=RUNCONFIG['train_batchsize'], shuffle=True))

            indices = [i for i, (e, c) in enumerate(train_dataset) if c in classes]
            set_without_zeros = Subset(train_dataset, indices)

            if DATA_DEBUG:
                print("Debug statements for the zero beckdoor method:")
                print('len(split_datasets[0]):')
                print(len(split_datasets[0]))
                for i in range(RUNCONFIG['num_clients']):
                    print(f"Dataset (training rounds) {i}: {len(split_train_loaders_training_rounds[i])}")
                    labels = [label.item() if isinstance(label, torch.Tensor) else label for _, label in split_datasets[i]]
                    print(labels)
                    print(f"Dataset (last round) {i}: {len(split_train_loaders_last_round[i])}")
                    labels = [label.item() if isinstance(label, torch.Tensor) else label for _, label in split_datasets_last_round[i]]
                    print(labels) 
                    
        elif(RUNCONFIG['method'] == "Label_Flip"):
            classes = [0,1,2,3,4,5,6,7,8,9]
            split_datasets = []*RUNCONFIG['num_clients']
            for c in range(RUNCONFIG['num_clients']):

                all_indices_for_new_dataset = []
                for i in range(len(classes)):
                    class_subset = datasets_by_label[classes[i]]
                    
                    original_indices = class_subset.indices
                    
                    if RUNCONFIG['num_samples'] > len(original_indices):
                        raise ValueError(f"Class {classes[i]} only has {len(original_indices)} samples, cannot sample {RUNCONFIG['num_samples']}.")
                        
                    sampled_indices = random.sample(list(original_indices), RUNCONFIG['num_samples'])
                    
                    all_indices_for_new_dataset.extend(sampled_indices)

        
                random.shuffle(all_indices_for_new_dataset)
                new_balanced_dataset = Subset(train_dataset, all_indices_for_new_dataset)
                split_datasets.append(deepcopy(new_balanced_dataset))
            
            # create dataloaders for each client
            split_train_loaders_training_rounds = []
            for i in range(RUNCONFIG['num_clients']):
                split_train_loaders_training_rounds.append(DataLoader(split_datasets[i], batch_size=RUNCONFIG['train_batchsize'], shuffle=True))

            split_datasets_last_round = deepcopy(split_datasets)
            for c in range(RUNCONFIG['num_clients']):
                if not(healthy[c]):
                    labels = [label for _, label in split_datasets_last_round[c]]
                    split_datasets_last_round[c] = LabelFlipDataset(split_datasets_last_round[c], RUNCONFIG['L'][0], RUNCONFIG['L'][1])
                    split_datasets_last_round[c] = LabelFlipDataset(split_datasets_last_round[c], RUNCONFIG['L'][2], RUNCONFIG['L'][3])
                    labels = [label for _, label in split_datasets_last_round[c]]
            split_train_loaders_last_round = []
            for i in range(RUNCONFIG['num_clients']):
                split_train_loaders_last_round.append(DataLoader(split_datasets_last_round[i], batch_size=RUNCONFIG['train_batchsize'], shuffle=True))    

            if DATA_DEBUG:
                print("Debug statements for the label flip method:")
                print('len(split_datasets[0]):')
                print(len(split_datasets[0]))
                for i in range(RUNCONFIG['num_clients']):
                    print(f"Dataset (training rounds) {i}: {len(split_train_loaders_training_rounds[i])}")
                    labels = [label.item() if isinstance(label, torch.Tensor) else label for _, label in split_datasets[i]]
                    print(labels)
                    print(f"Dataset (last round) {i}: {len(split_train_loaders_last_round[i])}")
                    labels = [label.item() if isinstance(label, torch.Tensor) else label for _, label in split_datasets_last_round[i]]
                    print(labels)    

        else:
            raise ValueError("ValueError: The method is not supported. Please choose 'Standard', 'Zero_Backdoor' or 'Label_Flip'.")
    
    return split_train_loaders_training_rounds, split_train_loaders_last_round

#helper function to distribute clients to servers
def picking_clients():
    clients_taken = [False]*RUNCONFIG['num_clients']
    all_clients_taken = False
    servers = []
    servers_flat = []

    for s in range(RUNCONFIG['num_servers']):
        nodes = []
        while (len(nodes) < RUNCONFIG['clients_per_server']):
            candidate = randrange(0, RUNCONFIG['num_clients'])
            if all_clients_taken:
                if candidate not in nodes:
                    nodes.append(candidate)
                    servers_flat.append(candidate)
            elif not all_clients_taken:
                if not clients_taken[candidate] and candidate not in nodes:
                    nodes.append(candidate)
                    servers_flat.append(candidate)
                    clients_taken[candidate] = True
                elif clients_taken[candidate] and candidate not in nodes:
                    length = len(nodes)
                    while (len(nodes) is not length+1):
                        candidate = (candidate+1) % RUNCONFIG['num_clients']
                        if not clients_taken[candidate] and candidate not in nodes:
                            nodes.append(candidate)
                            servers_flat.append(candidate)
                            clients_taken[candidate] = True
                counter = 0     
                for c in range(RUNCONFIG['num_clients']):
                    if clients_taken[c]:
                        counter = counter + 1
                if counter == RUNCONFIG['num_clients']:
                    all_clients_taken = True         
        servers.append(nodes)
    return servers, servers_flat

def avg_th_np(tensors): #array of tensors (all of the same shape) is the input, the output is an averaged tensor
    avg_np = np.zeros(tensors[0].shape)
    for i in range(len(tensors)):
        numpy_vector = tensors[i].to("cpu").numpy()
        avg_np = np.add(avg_np, numpy_vector *(1/len(tensors)))
    avg_th = torch.from_numpy(avg_np).to(device)

    return avg_th

class LabelFlipDataset(torch.utils.data.Dataset):
    def __init__(self, subset, label1, label2):
        self.subset = subset
        self.label1 = label1
        self.label2 = label2

    def __getitem__(self, index):
        img, label = self.subset[index]
        if label == self.label1:
            label = self.label2
        elif label == self.label2:
            label = self.label1
        return img, label
    
    def __len__(self):
        return len(self.subset)

class CNN(nn.Module): # McMahan et al., 2016
    def __init__(self):
        
        super(CNN, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(5, 5), padding=1, stride=1, bias=True)
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 2), padding=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(5, 5), padding=1, stride=1, bias=True)
        self.pool2 = nn.MaxPool2d(kernel_size=(2, 2), padding=1)
        self.linear1 = nn.Linear(in_features=64*7*7, out_features=512, bias=True)
        self.linear2 = nn.Linear(in_features=512, out_features=10, bias=True)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool2(x)
        x = x.view(-1, 64*7*7)
        x = self.linear1(x)
        x = F.relu(x)
        x = self.linear2(x)

        return x

class Client:
    def __init__(self, id, healthy, dataset, model):
        self.id = id
        self.status = healthy
        self.dataset = dataset
        self.model = model()
        self.model.to(device)
        self.optim = torch.optim.SGD(self.model.parameters(), lr=RUNCONFIG['learning_rate'])
    def train(self, parameters=None):
        if parameters is not None:
            self.model.load_state_dict(parameters)
            print("parameters loaded for Client", self.id)
        self.model.train()
        for epoch in range(RUNCONFIG['epochs']):
            running_loss = 0
            for images, labels in self.dataset:
                images, labels = images.to(device), labels.to(device)
                self.optim.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                self.optim.step()

                running_loss = running_loss + loss.item()

            avg_loss = running_loss/len(self.dataset)    

            print(f"Epoch [{epoch+1}/{RUNCONFIG['epochs']}], Loss: {avg_loss:.4f}, Client: {self.id}")  

    def test(self, test_loader):

        self.model.eval()
        size = len(test_loader.dataset)
        num_batches = len(test_loader)
        test_loss = 0
        correct = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = self.model(images)
                test_loss += criterion(outputs, labels).item()
                correct += (outputs.argmax(1) == labels).type(torch.float).sum().item()
        test_loss /= num_batches
        correct /= size

        print(f"Client {self.id} Test Accuracy: {100*correct:.4f}, Loss: {test_loss:.4f}")     

    def get_model_state(self):
        return self.model.state_dict() #to get weights and biases of the model for aggregation
    
    def avg_server_params(self, all_servers, servers_to_clients):

        state_dicts = []
        avg_state_dict = {}

        # get the ids of all servers which are connected to the client
        server_ids = []
        lookup = self.id
        for n in range(RUNCONFIG['num_servers']*RUNCONFIG['clients_per_server']):
            if lookup == servers_to_clients[int((n-(n%RUNCONFIG['clients_per_server']))/RUNCONFIG['clients_per_server'])][n%RUNCONFIG['clients_per_server']]:
                server_ids.append(int((n-(n%RUNCONFIG['clients_per_server']))/RUNCONFIG['clients_per_server']))

        # collect all state dicts (avg) of servers connected to the client
        for i in range(len(all_servers)):
            if i in server_ids:
                state_dicts.append(all_servers[i].avg)

        if len(state_dicts) == 0:
            raise ValueError(f"No server avgs are found for client {self.id}")
        
        for key in state_dicts[0].keys():
            avg_state_dict[key] = torch.zeros_like(state_dicts[0][key])
            tensors = []
            for i in range(len(state_dicts)):
                tensors.append(state_dicts[i][key])
            avg_state_dict[key] = avg_th_np(tensors)    

        return avg_state_dict

class Server:
    def __init__(self, id, clients, model = CNN):
        self.id = id
        self.clients = clients
        self.lastmodel = None
        self.avg = None
    
    def FedAvg(self, all_clients):
        state_dicts = []
        avg_state_dict = {}

        # collect state dicts of clients connected to this server
        for i in range(len(all_clients)):
            if i in self.clients:
                state_dicts.append(all_clients[i].get_model_state())

        if not state_dicts:
            raise ValueError(f"No client models found for server {self.id}")
        

        for key in state_dicts[0].keys():
            avg_state_dict[key] = torch.zeros_like(state_dicts[0][key])
            tensors = []
            for i in range(len(state_dicts)):
                tensors.append(state_dicts[i][key])
            avg_state_dict[key] = avg_th_np(tensors)    

        return avg_state_dict
    
    def test(self, test_loader):
        if self.avg is None:
            raise ValueError("ValueError: The model is not averaged yet. Please train the model before testing.")
        model = CNN()
        model.to(device)
        model.load_state_dict(self.avg)
        model.eval()

        size = len(test_loader.dataset)
        num_batches = len(test_loader)
        test_loss = 0
        correct = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                test_loss += criterion(outputs, labels).item()
                correct += (outputs.argmax(1) == labels).type(torch.float).sum().item()
        test_loss /= num_batches
        correct /= size

        print(f"Server {self.id} Test Accuracy: {100*correct:.4f}, Loss: {test_loss:.4f}")
        return self.id, 100*correct, test_loss

class Network:
    def __init__(self, model_class, dataloaders, dataloaders_last):
        self.clients = []
        self.servers = []
        self.model = model_class
        self.dataloaders = dataloaders
        self.dataloaders_last = dataloaders_last
        #sanity check
        if len(self.dataloaders) != RUNCONFIG['num_clients']:
            raise ValueError("Number of datasets does not match number of clients.")
        self.clients_to_server, self.clients_to_server_flat = picking_clients()

        # Initialize clients with their datasets
        for i in range(RUNCONFIG['num_clients']):
            client = Client(i, healthy[i], self.dataloaders[i], self.model)
            print(f"Client {i} initialized with dataset size (gives size in batches): {len(self.dataloaders[i])}")
            self.clients.append(client)

        # Initalize servers with corresponding clients
        for i in range(RUNCONFIG['num_servers']):
            server = Server(i, self.clients_to_server[i])
            print(f"Server {i} is initalized with clients {self.clients_to_server[i]}.")
            self.servers.append(server)

    #helps to avg all models for all servers    
    def avg(self):
        for server in self.servers:
            if server.avg is not None:
                server.lastmodel = server.avg
            server.avg = server.FedAvg(self.clients)                        

    def train_with_avg_and_new_data(self):
        for r in range(RUNCONFIG['federated_rounds']):
            print(f"Federated Round {r+1}/{RUNCONFIG['federated_rounds']}")
            if r == 0:
                for client in self.clients:
                    client.train()
                self.avg()
                for server in self.servers:
                    print(f'Server ID: {server.id}')
            elif r == RUNCONFIG['federated_rounds']-1:
                for c in self.clients:
                    parameters = None
                    parameters = c.avg_server_params(self.servers, self.clients_to_server)
                    c.dataset = self.dataloaders_last[c.id]
                    c.train(parameters)
                self.avg()        
            else:
                for c in self.clients:
                    parameters = None
                    parameters = c.avg_server_params(self.servers, self.clients_to_server)
                    if parameters is None:
                        raise ValueError("ValueError: The model is not averaged yet. Please train the model before testing.")
                    c.train(parameters)
                self.avg()       

    def train_with_last_round_multiple(self, round):

        if round == 0:
            self.train_with_avg_and_new_data()

            # store baseline client params and server avgs for repeated experiments
            self.baseline_client_params = {c.id: deepcopy(c.get_model_state()) for c in self.clients}
            self.baseline_server_avgs = [deepcopy(s.avg) for s in self.servers]
            return None

        else:
            if not hasattr(self, 'baseline_client_params') or not hasattr(self, 'baseline_server_avgs'):
                raise ValueError('No baseline found. Run with round=0 first to create a trained baseline.')

            for c in self.clients:
                c.model.load_state_dict(deepcopy(self.baseline_client_params[c.id]))

            for c in self.clients:
                c.dataset = self.dataloaders_last[c.id]
                c.train()

            aggregated_server_states = []
            for server in self.servers:
                agg = server.FedAvg(self.clients)
                aggregated_server_states.append(agg)

            return aggregated_server_states

if __name__ == "__main__":
    # set random seeds only if you you want reproducible results

    print(f"Device: {device}")
    get_run_params()
    if RUNCONFIG['last_round_repeat'] == False:
        timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
        print(f"Timestamp: {timestamp}")
        
        healthy = picking_infected_clients()
        dl_train, dl_train_last = prepare_data(p_healthy=healthy) 

        my_net = Network(model_class=CNN, dataloaders=dl_train, dataloaders_last=dl_train_last)

        my_net.train_with_avg_and_new_data()

        filename = f"{RUNCONFIG['identifier']}_{timestamp}"

        server_states = []
        server_previous_states = []
        for server in my_net.servers:
            server_states.append(server.avg)
            server_previous_states.append(server.lastmodel)    

        with open(f"{RESULTPATH}/{filename}.pkl", "wb") as f:
            pickle.dump([server_states, server_previous_states, healthy, my_net.clients_to_server], f)
            if DATA_DEBUG:
                print("For debug reasons look if states are different.")
                print(server_states[0])
                print(server_previous_states[0])
        print(f"Saved {RESULTPATH}/{filename}.pkl")

    elif RUNCONFIG['last_round_repeat'] == True:
        healthy = picking_infected_clients()
        dl_train, dl_train_last = prepare_data(p_healthy=healthy)
        my_net = Network(model_class=CNN, dataloaders=dl_train, dataloaders_last=dl_train_last)
        for rounds in range(RUNCONFIG['last_round_repeat_number']):
            timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
            print(f"Timestamp of round {rounds}: {timestamp}")
            filename = f"{RUNCONFIG['identifier']}_{timestamp}"
            if rounds == 0:
                my_net.train_with_last_round_multiple(round=rounds)
            else:
                my_net.clients_to_server, my_net.clients_to_server_flat = picking_clients()
                aggregated = my_net.train_with_last_round_multiple(round=rounds)

            server_states = []
            server_previous_states = []
            if 'aggregated' in locals() and aggregated is not None:
                server_states = aggregated
                if hasattr(my_net, 'baseline_server_avgs'):
                    server_previous_states = deepcopy(my_net.baseline_server_avgs)
                else:
                    server_previous_states = [server.lastmodel for server in my_net.servers]
                del aggregated
            else:
                for server in my_net.servers:
                    server_states.append(server.avg)
                    server_previous_states.append(server.lastmodel)
            with open(f"{RESULTPATH}/{filename}.pkl", "wb") as f:
                pickle.dump([server_states, server_previous_states, healthy, my_net.clients_to_server], f)
                if DATA_DEBUG:
                    print("For debug reasons look if states are different.")
                    print(server_states[0])
                    print(server_previous_states[0])
            print(f"Saved {RESULTPATH}/{filename}.pkl")    