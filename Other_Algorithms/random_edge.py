import numpy as np
import sys
sys.path.append(r"/root/autodl-fs/PMHA/Pre-Matching-based-Hierarchical-Auction/")
from Strategy.strategy import action

class RE_agent(object):
    
    def __init__(
        self,
    ) -> None:
        pass
        
    def generate_action(
        self,
        client_vehicle_number : int,
        server_vehicle_number : int,
        edge_node_number : int,
        cloud_node_number : int,
    ) -> action:
        offloading_decision = np.zeros((client_vehicle_number, server_vehicle_number + edge_node_number + cloud_node_number + 1), dtype = np.int64)
        computing_resource_decision = np.zeros((client_vehicle_number, server_vehicle_number + edge_node_number + cloud_node_number + 1), dtype = np.float64)
        for _ in range(client_vehicle_number):
            offloading_node = np.random.randint(0, edge_node_number)
            offloading_decision[_, 1 + server_vehicle_number + offloading_node] = 1
            computing_resource_decision[_, 1 + server_vehicle_number + offloading_node] = np.random.uniform(0, 1)
        action_obj = action(client_vehicle_number, server_vehicle_number, edge_node_number, cloud_node_number)
        action_obj.set_offloading_decision(offloading_decision)
        action_obj.set_computing_resource_decision(computing_resource_decision)
        for i in range(server_vehicle_number + edge_node_number + cloud_node_number + 1):
            if i >= (1 + server_vehicle_number) and i < (1 + server_vehicle_number + edge_node_number) and np.sum(action_obj.get_computing_resource_decision()[:, i]) > 1:
                soft_max = np.exp(action_obj.get_computing_resource_decision()[:, i]) / np.sum(np.exp(action_obj.get_computing_resource_decision()[:, i]))
                action_obj.set_computing_resource_decision_of_offloaded_node(i, soft_max)
        if not action_obj.check_validity():
            raise Exception("Invalid action")
        return action_obj


