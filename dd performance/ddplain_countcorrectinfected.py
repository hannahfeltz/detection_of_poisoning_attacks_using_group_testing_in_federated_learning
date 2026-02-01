import math
import csv
import random
from random import randrange
from copy import deepcopy

NUM_CLIENTS = 100
MIN_SERVERS = 23
MAX_SERVERS = 60
MIN_CLIENTS_PER_SERVER = 5
MAX_CLIENTS_PER_SERVER = 35
CPS_RANGE = range(MIN_CLIENTS_PER_SERVER, MAX_CLIENTS_PER_SERVER+1)
THETA = 0.25
INFECTED_CLIENTS = math.floor(NUM_CLIENTS**THETA)
HEALTHY_CLIENTS = NUM_CLIENTS - INFECTED_CLIENTS
NUM_SERVERS_NEEDED_FOR_DD = math.ceil((max(THETA, 1-THETA)/(math.log(2)**2))*(NUM_CLIENTS**THETA)*(math.log(NUM_CLIENTS)))
METHOD = "Standard"
HEADERS = ['Nummber of Servers', 'Success Rate']

print(f"Number of clients: {NUM_CLIENTS}, infected clients: {INFECTED_CLIENTS}, healthy clients: {HEALTHY_CLIENTS}, with theta: {THETA}, method: {METHOD}, servers start: {MIN_SERVERS}, servers end: {MAX_SERVERS}, clients per server: {CPS_RANGE}, servers needed for DD: {NUM_SERVERS_NEEDED_FOR_DD}")

def picking_clients():
    clients_taken = [False]*NUM_CLIENTS
    all_clients_taken = False
    servers = []
    servers_flat = []

    for s in range(NUM_SERVERS):
        nodes = []
        while (len(nodes) < CLIENTS_PER_SERVER):
            candidate = randrange(0, NUM_CLIENTS)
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
                        candidate = (candidate+1) % NUM_CLIENTS
                        if not clients_taken[candidate] and candidate not in nodes:
                            nodes.append(candidate)
                            servers_flat.append(candidate)
                            clients_taken[candidate] = True
                counter = 0     
                for c in range(NUM_CLIENTS):
                    if clients_taken[c]:
                        counter = counter + 1
                if counter == NUM_CLIENTS:
                    all_clients_taken = True         
        servers.append(nodes)
    return servers, servers_flat

#helper function for picking random infected clients
def picking_infected_clients():
    infected_clients = [True]*NUM_CLIENTS
    for c in range(INFECTED_CLIENTS):
        candidate = randrange(0, NUM_CLIENTS)
        if infected_clients[candidate]:
            infected_clients[candidate] = False
        else:
            while not infected_clients[candidate]:
                candidate = (candidate+1) % NUM_CLIENTS
            infected_clients[candidate] = False
    return infected_clients

def servers_ground_truth(infected_clients, clients_to_server):
    servers = [True]*NUM_SERVERS
    for s in range(NUM_SERVERS):
        for c in range(CLIENTS_PER_SERVER):
            if not infected_clients[clients_to_server[CLIENTS_PER_SERVER*s + c]]:
                servers[s] = False
    return servers

def diff(infected_clients_truth, infected_clients_check):
    diff = 0
    for i in range(len(infected_clients_truth)):
        if infected_clients_truth[i] != infected_clients_check[i]:
            diff += 1
    return diff

#DD algorithm for returning infected clients
def dd_algo(servers, clients_and_servers): #all have to be 1d (boolean) arrays
    clients_and_servers_dd = deepcopy(clients_and_servers)
    #print(f"Clients and servers initialized with: {clients_and_servers}")
    clients_dd_truth = [2]*NUM_CLIENTS #2 means unknown/not checked yet, 0 means healthy, 1 means infected | 
    #print(f"Clients dd truth initialized with: {clients_dd_truth}")
    #all healthy servers lead to healthy clients
    for c in range(NUM_CLIENTS):
        for s in range(NUM_SERVERS):
            candidate = clients_and_servers[CLIENTS_PER_SERVER*s:(CLIENTS_PER_SERVER*(s+1))]
            if c in candidate and servers[s]:
                clients_dd_truth[c] = 0
    #print(f"Clients dd truth after first check: {clients_dd_truth}")

    #pop healthy clients from list: change them to -1
    for i in range(len(clients_and_servers_dd)):
        if clients_dd_truth[clients_and_servers[i]] == 0:
            clients_and_servers_dd[i] = -1

    #mark all clients which belong to a positive server with cardinality 1 as infected
    for s in range(NUM_SERVERS):
        counter = 0
        for c in range(CLIENTS_PER_SERVER):
            if clients_and_servers_dd[CLIENTS_PER_SERVER*s + c] == -1:
                counter += 1
        if counter == CLIENTS_PER_SERVER - 1:
            for c in range(CLIENTS_PER_SERVER):
                if clients_and_servers_dd[CLIENTS_PER_SERVER*s + c] != -1:
                    infected = clients_and_servers_dd[CLIENTS_PER_SERVER*s + c]
                    clients_dd_truth[infected] = 1

    clients_dd_truth_extended = deepcopy(clients_dd_truth)              
    #all remaining unknown clinets are marked as uninfected
    for c in range(NUM_CLIENTS):
        if clients_dd_truth[c] == 0:
            clients_dd_truth[c] = True
        elif clients_dd_truth[c] == 1:
            clients_dd_truth[c] = False
        elif clients_dd_truth[c] == 2:
            clients_dd_truth[c] = True
        else:
            raise ValueError("ValueError: clients_dd_truth has an unexpected value.")
    #print(f"Clients dd truth after second check: {clients_dd_truth}")

    return clients_dd_truth, clients_dd_truth_extended #bool array, extended array with 0, 1, 2

# 2. Prepare the data structure to hold all results
# Keys will be NUM_SERVERS (10 to 30), values will be a list of 'acc' for each CPS.
# Initialize with NUM_SERVERS as keys.
all_results = {server: [] for server in range(MIN_SERVERS, MAX_SERVERS + 1)}
# This list will store the specific CPS values tested, used for the header.
tested_cps_values = [] 

# 3. Outer loop: Iterate through the CPS values to run the simulations
for cps in CPS_RANGE:
    CLIENTS_PER_SERVER = cps
    tested_cps_values.append(cps)
    
    print(f"--- Running simulation for CPS: {CLIENTS_PER_SERVER} ---")
    
    # Inner loop: Iterate through the number of servers
    for server in range(MIN_SERVERS, MAX_SERVERS + 1):
        NUM_SERVERS = server
        acc = 0
        
        # Innermost loop: Run the 100 iterations (simulations)
        for i in range(100):
            # Your original simulation logic:
            mapping, mapping_flat = picking_clients()
            healthy = picking_infected_clients()
            servers = servers_ground_truth(healthy, mapping_flat)
            result_dd_bool, result_dd_int = dd_algo(servers, mapping_flat)
            
            for c in range(NUM_CLIENTS):
                if not healthy[c]:
                    if healthy[c] == result_dd_bool[c]:
                        acc = acc + 1
        acc = acc / INFECTED_CLIENTS    
        
        # Store the 'acc' result in the dictionary for the current 'server'
        all_results[server].append(acc)
        # print(f"Server {server}: Acc = {acc}") # Optional: check progress

print("--- All simulations complete. Writing to CSV. ---")

# 4. Define the final single CSV file name
# Note: Removed CPS from filename as this file aggregates all CPS results
CSV_FILE = f"CL{NUM_CLIENTS}INFCL{INFECTED_CLIENTS}HEALCL{HEALTHY_CLIENTS}THETA{THETA}SERforDD{NUM_SERVERS_NEEDED_FOR_DD}_ALL_CPS.csv"

# 5. Prepare the Headers
# The first header column is 'NUM_SERVERS', followed by the specific CPS values.
HEADERS = ['NUM_SERVERS'] + [f'CPS={c}' for c in tested_cps_values]

# 6. Write all collected data to the single CSV file
try:
    with open(CSV_FILE, 'w', newline='') as file:
        writer = csv.writer(file)
        
        # Write the header row
        writer.writerow(HEADERS)
        
        # Write the data rows
        # Iterate over the server keys in the sorted dictionary
        for server, acc_list in sorted(all_results.items()):
            # The row starts with the server number, followed by the list of accuracies
            row = [server] + acc_list
            writer.writerow(row)
            
    print(f"Successfully created combined CSV file: {CSV_FILE}")
    print(f"Data includes 'acc' for CPS ranging from {min(tested_cps_values)} to {max(tested_cps_values)}.")
    
except Exception as e:
    print(f"Error writing combined CSV file: {e}")   
