import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import math
import pickle
import json
import pandas as pd
import os
from copy import deepcopy
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from sklearn.metrics import confusion_matrix
from numpy import linalg as la
from pathlib import Path

RUNCONFIG = {}
RESULTPATH = "results/"
DATAFRAMES_PATH = "dataframes/"
DATA_DEBUG = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
criterion = nn.CrossEntropyLoss()
TEST_LOADER = None

def find_all_jsons():
    jsons = list(Path(RESULTPATH).glob(f"*.json"))
    inp = -1
    while inp < 0 or inp > len(jsons):
        for i, v in enumerate(jsons):
            print(i, v)
        inp = input(f"Which JSON should be tested?")
        inp = int(inp)

    filename_json = jsons[inp]
    identifier = filename_json.stem

    return identifier, filename_json

def generate_df_results():
    df_results = pd.DataFrame(columns=["Run", "Server ID", "Ground Truth", "Difference", "Confusion Matrix", "Accuracy", "Loss"])
    return df_results

def import_runconfig(filename):
    with open(filename, "r") as f:
        global RUNCONFIG
        RUNCONFIG = json.load(f)

    # These values are not part of the hash nor json, since they can be computed on the go
    RUNCONFIG['infected_clients'] = math.floor(RUNCONFIG['num_clients']**RUNCONFIG['theta'])
    RUNCONFIG['healthy_clients'] = RUNCONFIG['num_clients'] - RUNCONFIG['infected_clients']
    RUNCONFIG['num_servers_needed_for_dd'] = math.ceil((max(RUNCONFIG['theta'], 1-RUNCONFIG['theta'])/(math.log(2)**2))*(RUNCONFIG['num_clients']**RUNCONFIG['theta'])*(math.log(RUNCONFIG['num_clients'])))
    
    if RUNCONFIG['num_servers']*RUNCONFIG['clients_per_server'] < RUNCONFIG['num_clients']:
        raise ArithmeticError("ArithmeticError: The number of servers is to small, some clients will not get a server to connect with.")

    if RUNCONFIG['num_servers_needed_for_dd'] > RUNCONFIG['num_servers']:
        print(f"Pay attention: The number of servers is to small, {RUNCONFIG['num_servers_needed_for_dd']} servers are needed for the DD algorithm, but only {RUNCONFIG['num_servers']} are available.")

# expects a array of infected client ids and clients to server flat
def servers_ground_truth(infected_clients, clients_to_server):
    servers = [True]*RUNCONFIG['num_servers']
    for s in range(RUNCONFIG['num_servers']):
        for c in range(RUNCONFIG['clients_per_server']):
            if not infected_clients[clients_to_server[RUNCONFIG['clients_per_server']*s + c]]:
                servers[s] = False
    return servers

def diff(infected_clients_truth, infected_clients_check):
    diff = 0
    for i in range(len(infected_clients_truth)):
        if infected_clients_truth[i] != infected_clients_check[i]:
            diff += 1
    return diff


def norm_th_np(sd1, sd2, norm_type):
    diffs = []

    for key in sd1.keys():
        t1 = sd1[key].detach().cpu().numpy()
        t2 = sd2[key].detach().cpu().numpy()

        diffs.append((t1 - t2).ravel())  # flatten

    diff_vec = np.concatenate(diffs)
    dist = la.norm(diff_vec, ord=norm_type)
    return dist

def prepare_test_data():
    transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.5,), (0.5,))])

    test_dataset = datasets.FashionMNIST(root='./data', train=False, transform=transform, download=True)
    test_loader = DataLoader(test_dataset, batch_size=RUNCONFIG['test_batchsize'], shuffle=False)
    global TEST_LOADER
    TEST_LOADER = deepcopy(test_loader)
    # for each method there are: A) split datasets for normal training B) split datasets for last round of training C) test loader
    if RUNCONFIG['data_disjunct']:

        if RUNCONFIG['method'] == "Standard":
            method_test_loader = deepcopy(test_loader)

            if DATA_DEBUG:
                print(f"Test loader: {len(method_test_loader)}")    

        elif RUNCONFIG['method'] == "Zero_Backdoor":
            class_zero = [0, 1]
            indices = [i for i, (e, c) in enumerate(test_dataset) if c in class_zero]
            set_only_zeros = Subset(test_dataset, indices)

            method_test_loader = DataLoader(set_only_zeros, batch_size=RUNCONFIG['test_batchsize'], shuffle=False)

            if DATA_DEBUG:
                print(f"Test loader: {len(method_test_loader)}") 

        elif RUNCONFIG['method'] == "Label_Flip":
            #testing only with the labels which are switched
            class_label = RUNCONFIG['L'] #[L1,L2,L3,L4]
            indices = [i for i, (e, c) in enumerate(test_dataset) if c in class_label]
            set_only_flipped_labels = Subset(test_dataset, indices)

            method_test_loader = DataLoader(set_only_flipped_labels, batch_size=RUNCONFIG['test_batchsize'], shuffle=False)

            if DATA_DEBUG:
                print(f"Test loader: {len(method_test_loader)}")    

        else:
            raise ValueError("ValueError: The method is not supported. Please choose 'Standard', 'Zero_Backdoor' or 'Label_Flip'.")

    # here, the client will choose NUM_SAMPLES samples from each class (with possible duplicates among clients)
    else:
        if (RUNCONFIG['method'] == "Standard"):

            method_test_loader = deepcopy(test_loader)

            if DATA_DEBUG:
                print(f"Test loader: {len(method_test_loader)}")

        elif(RUNCONFIG['method'] == "Zero_Backdoor"):

            class_zero = [0, 1]
            indices = [i for i, (e, c) in enumerate(test_dataset) if c in class_zero]
            set_only_zeros = Subset(test_dataset, indices)

            method_test_loader = DataLoader(set_only_zeros, batch_size=RUNCONFIG['test_batchsize'], shuffle=False)

            if DATA_DEBUG:
                print(f"Test loader: {len(method_test_loader)}")    
                    
        elif(RUNCONFIG['method'] == "Label_Flip"):
            #testing only with the labels which are switched
            class_label = RUNCONFIG['L']
            indices = [i for i, (e, c) in enumerate(test_dataset) if c in class_label]
            set_only_zeros = Subset(test_dataset, indices)

            method_test_loader = DataLoader(set_only_zeros, batch_size=RUNCONFIG['test_batchsize'], shuffle=False)

            if DATA_DEBUG:
                print(f"Test loader: {len(method_test_loader)}")    

        else:
            raise ValueError("ValueError: The method is not supported. Please choose 'Standard', 'Zero_Backdoor' or 'Label_Flip'.")
    
    return method_test_loader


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

class Server:
    def __init__(self, id, clients, model = CNN):
        self.id = id
        self.clients = clients
        self.lastmodel = None
        self.avg = None
        
    def test_acc_loss(self, test_loader):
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
        return [100*correct, test_loss]
    
    def test_conf_matr(self, test_loader):

        if self.avg is None:
            raise ValueError("ValueError: The model is not averaged yet. Please train the model before testing.")

        model = CNN()
        model.to(device)
        model.load_state_dict(self.avg)
        model.eval()

        test_loss = 0
        correct = 0

        # For confusion matrix
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)

                # Compute metrics
                preds = outputs.argmax(1)
                test_loss += criterion(outputs, labels).item()
                correct += (preds == labels).type(torch.float).sum().item()

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

            cm = confusion_matrix(
                all_labels,
                all_preds,
            )
            print(f"Server {self.id} Conf Matr.: {cm}")
            return [cm]

    def test_diff_models(self, method = 2):
        dist = norm_th_np(self.avg, self.lastmodel, norm_type=method)
        print(f"Distance measure between models with method {method} is: {dist}")
        return [dist]
    
    def test(self, test_loader, method = 2):
        res_diff = self.test_diff_models(method=method)
        res_conf = self.test_conf_matr(TEST_LOADER)
        res_acc_loss = self.test_acc_loss(test_loader)
        res = res_diff + res_conf + res_acc_loss
        return res   

class TestingNetwork:
    def __init__(self, model_class):
        self.servers = []
        self.model = model_class

        for i in range(RUNCONFIG['num_servers']):
            server = Server(i, [])
            self.servers.append(server)

if __name__ == "__main__":
    identifier, filename_json = find_all_jsons()
    import_runconfig(filename_json)
    print(f"Identifier: {identifier}")
    files = list(Path(RESULTPATH).glob(f"{identifier}_*.pkl"))
    df_res = generate_df_results()
    cps = []
    healthy_all = []
    round = 0
    for filename in files:
        picklename = str(filename)
        with open(picklename,"rb") as f:
            [server_states, server_previous_states, healthy, net_clients_to_server] = pickle.load(f)

        clients_to_server_1d = [x for row in net_clients_to_server for x in row]
        cps.append(clients_to_server_1d)
        healthy_all.append(healthy)
        test_data = prepare_test_data()
        my_net = TestingNetwork(model_class=CNN)
        ser_ground_truth = servers_ground_truth(healthy, clients_to_server_1d)
        print(ser_ground_truth)
        for server in my_net.servers:
            server.avg = server_states[server.id]
            server.lastmodel = server_previous_states[server.id]
            res = server.test(test_data, method=2)
            full_result = [round, server.id, ser_ground_truth[server.id]] + res
            df_res.loc[len(df_res)] = full_result
        round = round + 1

    print(df_res)
    filename = f"df_{identifier}.pkl"
    filepath = os.path.join(DATAFRAMES_PATH, filename)
    with open(filepath, "wb") as f:
        pickle.dump([df_res, cps, healthy_all], f)