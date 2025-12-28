from typing import List
import numpy as np
import sys
sys.path.append(r"/root/autodl-fs/PMHA/Pre-Matching-based-Hierarchical-Auction/")
from Other_Algorithms.VEC.player import auction_buyer, auction_seller
from Objects.task_object import task
from Objects.vehicle_object import vehicle
from Objects.edge_node_object import edge_node
from Objects.cloud_server_object import cloud_server
from Strategy.strategy import action
from Utilities.conversion import cover_MB_to_bit, cover_GHz_to_Hz, cover_Hz_to_GHz, cover_bit_to_MB

def init_buyers_and_sellers_at_edge_cloud_auction(
    client_vehicles: List[vehicle],
    edge_nodes: List[edge_node],
    cloud: cloud_server,
    tasks: List[task],
    server_vehicle_number: int,
    offloading_decision: np.ndarray,  # client vehicle index * (server_vehicle_number + edge_node_number)
    action: action,
    now: int,
) -> tuple[action, List[auction_buyer], List[auction_seller]]:
    buyers = list()
    sellers = list()
    output_action = action
    edge_tasks_tuple_list = list()
    for edge_node_index in range(len(edge_nodes)):
        edge_node = edge_nodes[edge_node_index]
        tasks_tuple_list = list()
        for client_vehicle_index in range(len(client_vehicles)):
            if offloading_decision[client_vehicle_index][server_vehicle_number + edge_node_index] == 1:
                tasks_list = client_vehicles[client_vehicle_index].get_tasks_by_time(now=now)
                for task_tuple in tasks_list:
                    tasks_tuple_list.append((client_vehicle_index, task_tuple[1]))
        edge_tasks_tuple_list.append(tasks_tuple_list)
        requested_computing_resources = 0       # cycles
        requested_computing_resources_at_local = 0       # cycles
        requested_computing_resources_at_vehicle = 0        # cycles
        requested_computing_resources_at_local_edge = 0     # cycles
        requested_computing_resources_at_other_edge = 0     # cycles
        requested_computing_resources_at_cloud = 0          # cycles
        requested_storage_resources = 0         # bits
        for task_tuple in tasks_tuple_list:
            requested_computing_resources += tasks[task_tuple[1]].get_requested_computing_resources()
            requested_computing_resources_at_local += tasks[task_tuple[1]].get_requested_computing_resources_at_local()
            requested_computing_resources_at_vehicle += tasks[task_tuple[1]].get_requested_computing_resources_at_vehicle()
            requested_computing_resources_at_local_edge += tasks[task_tuple[1]].get_requested_computing_resources_at_local_edge()
            requested_computing_resources_at_other_edge += tasks[task_tuple[1]].get_requested_computing_resources_at_other_edge()
            requested_computing_resources_at_cloud += tasks[task_tuple[1]].get_requested_computing_resources_at_cloud()
            requested_storage_resources += cover_MB_to_bit(tasks[task_tuple[1]].get_input_data_size())
        
        requested_computing_resources_at_local_edge_GHz = cover_Hz_to_GHz(requested_computing_resources_at_local_edge)
        requested_storage_resources_MB = cover_bit_to_MB(requested_storage_resources)
        
        edge_node_available_computing_capability_GHz = edge_node.get_available_computing_capability(now=now)
        edge_node_available_storage_capability_MB = edge_node.get_available_storage_capability(now=now)
        
        
        edge_node_available_computing_capability = cover_GHz_to_Hz(edge_node.get_available_computing_capability(now=now))
        edge_node_available_storage_capability = cover_MB_to_bit(edge_node.get_available_storage_capability(now=now))
        
        for task_tuple in tasks_tuple_list:
            # print("requested_computing_resources:", cover_Hz_to_GHz(tasks[task_tuple[1]].get_requested_computing_resources_at_local_edge()))
            # print("edge_node_available_computing_capability:", cover_Hz_to_GHz(edge_node_available_computing_capability))
            # print("requested_storage_resources:", tasks[task_tuple[1]].get_input_data_size())
            # print("edge_node_available_storage_capability:", cover_bit_to_MB(edge_node_available_storage_capability))
            # print("tasks[task_tuple[1]].get_requested_computing_resources_at_local_edge() < edge_node_available_computing_capability: ", tasks[task_tuple[1]].get_requested_computing_resources_at_local_edge() < edge_node_available_computing_capability)
            # print("cover_MB_to_bit(tasks[task_tuple[1]].get_input_data_size()) < edge_node_available_storage_capability: ", cover_MB_to_bit(tasks[task_tuple[1]].get_input_data_size()) < edge_node_available_storage_capability)
            if tasks[task_tuple[1]].get_requested_computing_resources_at_local_edge() < edge_node_available_computing_capability and \
                cover_MB_to_bit(tasks[task_tuple[1]].get_input_data_size()) < edge_node_available_storage_capability:
                output_action.set_offloading_decision_of_vehicle_to_edge_node(
                    client_vehicle_index=task_tuple[0],
                    edge_node_index=edge_node_index,
                    offloading_decision=1,
                )
                output_action.set_computing_resource_decision_of_vehicle_to_edge_node(
                    client_vehicle_index=task_tuple[0],
                    edge_node_index=edge_node_index,
                    computing_resource_decision=tasks[task_tuple[1]].get_requested_computing_resources_at_local_edge() / cover_GHz_to_Hz(edge_node.get_available_computing_capability(now=now)),
                )
                requested_computing_resources = max(0, requested_computing_resources - tasks[task_tuple[1]].get_requested_computing_resources())
                requested_computing_resources_at_local = max(0, requested_computing_resources_at_local - tasks[task_tuple[1]].get_requested_computing_resources_at_local())
                requested_computing_resources_at_vehicle = max(0, requested_computing_resources_at_vehicle - tasks[task_tuple[1]].get_requested_computing_resources_at_vehicle())
                requested_computing_resources_at_local_edge = max(0, requested_computing_resources_at_local_edge - tasks[task_tuple[1]].get_requested_computing_resources_at_local_edge())
                requested_computing_resources_at_other_edge = max(0, requested_computing_resources_at_other_edge - tasks[task_tuple[1]].get_requested_computing_resources_at_other_edge())
                requested_computing_resources_at_cloud = max(0, requested_computing_resources_at_cloud - tasks[task_tuple[1]].get_requested_computing_resources_at_cloud())
                requested_storage_resources = max(0, requested_storage_resources - cover_MB_to_bit(tasks[task_tuple[1]].get_input_data_size()))
                
                edge_node_available_computing_capability = max(0, edge_node_available_computing_capability - tasks[task_tuple[1]].get_requested_computing_resources_at_local_edge())
                edge_node_available_storage_capability = max(0, edge_node_available_storage_capability - cover_MB_to_bit(tasks[task_tuple[1]].get_input_data_size()))
                
            else:
                output_action.set_offloading_decision_of_vehicle_to_edge_node(
                    client_vehicle_index=task_tuple[0],
                    edge_node_index=edge_node_index,
                    offloading_decision=0,
                )
                output_action.set_computing_resource_decision_of_vehicle_to_edge_node(
                    client_vehicle_index=task_tuple[0],
                    edge_node_index=edge_node_index,
                    computing_resource_decision=0,
                )
                # vehicle_indexs = list()
                # vehicle_indexs.append(task_tuple[0])
                # buyers.append(auction_buyer(
                #     buyer_type="edge_node",
                #     index=edge_node_index,
                #     vehicle_indexs=vehicle_indexs,
                #     time_slot_index=now,
                #     requested_computing_resources=tasks[task_tuple[1]].get_requested_computing_resources(),
                #     requested_computing_resources_at_local=tasks[task_tuple[1]].get_requested_computing_resources_at_local(),
                #     requested_computing_resources_at_vehicle=tasks[task_tuple[1]].get_requested_computing_resources_at_vehicle(),
                #     requested_computing_resources_at_local_edge=tasks[task_tuple[1]].get_requested_computing_resources_at_local_edge(),
                #     requested_computing_resources_at_other_edge=tasks[task_tuple[1]].get_requested_computing_resources_at_other_edge(),
                #     requested_computing_resources_at_cloud=tasks[task_tuple[1]].get_requested_computing_resources_at_cloud(),
                #     requested_storage_resources=cover_MB_to_bit(tasks[task_tuple[1]].get_input_data_size()),
                #     bid=0,
                #     payment=0,
                # ))
        
        print("requested_computing_resources_at_other_edge: ", requested_computing_resources_at_other_edge)
        print("requested_computing_resources_at_cloud: ", requested_computing_resources_at_cloud)
        print("requested_storage_resources: ", requested_storage_resources)
        print("requested_computing_resources_at_local_edge: ", requested_computing_resources_at_local_edge)
        
        if edge_node_available_computing_capability > cover_GHz_to_Hz(1) and edge_node_available_storage_capability > 0:
            sellers.append(auction_seller(
                seller_type="edge_node",
                index=edge_node_index,
                time_slot_index=now,
                offered_computing_resources=edge_node_available_computing_capability,
                offered_storage_resources=edge_node_available_storage_capability,
                ask=0,
                payment=0,
            ))
    
    sellers.append(auction_seller(
        seller_type="cloud",
        index=0,
        time_slot_index=now,
        offered_computing_resources=cover_GHz_to_Hz(cloud.get_available_computing_capability(now=now)),
        offered_storage_resources=cover_MB_to_bit(cloud.get_available_storage_capability(now=now)),
        ask=0,
        payment=0,
    ))
    
    return output_action, buyers, sellers, edge_tasks_tuple_list

def init_bids_and_asks_of_edge_cloud_auction(
    buyers: List[auction_buyer],
    sellers: List[auction_seller],
) -> tuple[List[auction_buyer], List[auction_seller]]:
    buyer_num = len(buyers)
    random_bids = np.random.uniform(0, 1, buyer_num)
    for buyer_index in range(buyer_num):
        random_bid_price = random_bids[buyer_index]
        bid = random_bid_price * buyers[buyer_index].get_requested_computing_resources()
        buyers[buyer_index].set_bid(bid)
    sorted_buyers = sorted(buyers, key=lambda x: x.get_bid(), reverse=True)
    seller_num = len(sellers)
    random_asks = np.random.uniform(0, 1, seller_num)
    for seller_index in range(seller_num):
        random_ask_price = random_asks[seller_index]
        sellers[seller_index].set_ask(random_ask_price)
    sorted_sellers = sorted(sellers, key=lambda x: x.get_ask())
    return sorted_buyers, sorted_sellers

def resource_allocation_and_pricing_of_edge_cloud_auction(
    buyers_list: List[auction_buyer],
    sellers_list: List[auction_seller],
    action: action,
    edge_tasks_tuple_list: List[List[tuple[int, int]]],
    tasks: List[task],
):  
    output_buyers_list = buyers_list
    output_sellers_list = sellers_list
    output_action = action
    offloading_decision = np.zeros((len(output_buyers_list), len(output_sellers_list)))
    for seller_index in range(len(output_sellers_list)):
        print("seller index: ", seller_index)
        requested_computing_resources = 0
        requested_storage_resources = 0
        if output_sellers_list[seller_index].get_type() == "edge_node":
            print("seller type: edge node")  
            for buyer_index in range(len(output_buyers_list)):
                requested_computing_resources += output_buyers_list[buyer_index].get_requested_computing_resources_at_other_edge()
                requested_storage_resources += output_buyers_list[buyer_index].get_requested_storage_resources()
                print("offered_computing_resources():", output_sellers_list[seller_index].get_offered_computing_resources())
                print("requested_computing_resources:", requested_computing_resources)
                print("offered_storage_resources():", output_sellers_list[seller_index].get_offered_storage_resources())
                print("requested_storage_resources:", requested_storage_resources)
                if output_sellers_list[seller_index].get_offered_computing_resources() >= requested_computing_resources and \
                    output_sellers_list[seller_index].get_offered_storage_resources() >= requested_storage_resources:
                    offloading_decision[buyer_index][seller_index] = 1
                else:
                    break
        elif output_sellers_list[seller_index].get_type() == "cloud":
            print("seller type: cloud")
            for buyer_index in range(len(output_buyers_list)):
                requested_computing_resources += output_buyers_list[buyer_index].get_requested_computing_resources_at_cloud()
                requested_storage_resources += output_buyers_list[buyer_index].get_requested_storage_resources()
                print("offered_computing_resources():", output_sellers_list[seller_index].get_offered_computing_resources())
                print("requested_computing_resources:", requested_computing_resources)
                print("offered_storage_resources():", output_sellers_list[seller_index].get_offered_storage_resources())
                print("requested_storage_resources:", requested_storage_resources)
                if output_sellers_list[seller_index].get_offered_computing_resources() >= requested_computing_resources and \
                    output_sellers_list[seller_index].get_offered_storage_resources() >= requested_storage_resources:
                    offloading_decision[buyer_index][seller_index] = 1
                else:
                    break
    
    print("offloading_decision: ")
    print(offloading_decision)
    
    for buyer_index in range(len(output_buyers_list)):
        min_ask = 1
        min_index = -1
        for seller_index in range(len(output_sellers_list)):
            if offloading_decision[buyer_index][seller_index] == 1 and output_sellers_list[seller_index].get_ask() < min_ask:
                min_ask = output_sellers_list[seller_index].get_ask()
                min_index = seller_index
        if min_index != -1:
            offloading_decision[buyer_index][min_index] = 1
            if output_sellers_list[min_index].get_type() == "edge_node":
                vehicle_indexs = output_buyers_list[buyer_index].get_vehicle_indexs()
                for vehicle_index in vehicle_indexs:
                    requested_computing_resources = 0
                    tasks_tuple_list = edge_tasks_tuple_list[sellers_list[min_index].get_index()]
                    for task_tuple in tasks_tuple_list:
                        if task_tuple[0] == vehicle_index:
                            requested_computing_resources += tasks[task_tuple[1]].get_requested_computing_resources_at_other_edge()
                    output_action.set_offloading_decision_of_vehicle_to_edge_node(
                        client_vehicle_index=vehicle_index,
                        edge_node_index=output_sellers_list[min_index].get_index(),
                        offloading_decision=1,
                    )
                    # Clip computing_resource_decision to valid range to avoid numerical issues
                    offered = output_sellers_list[min_index].get_offered_computing_resources()
                    if offered > 0:
                        decision = np.clip(requested_computing_resources / offered, 0.001, 1.0)
                    else:
                        decision = 1.0
                    output_action.set_computing_resource_decision_of_vehicle_to_edge_node(
                        client_vehicle_index=vehicle_index,
                        edge_node_index=output_sellers_list[min_index].get_index(),
                        computing_resource_decision=decision,
                    )
            elif output_sellers_list[min_index].get_type() == "cloud":
                vehicle_indexs = output_buyers_list[buyer_index].get_vehicle_indexs()
                for vehicle_index in vehicle_indexs:
                    requested_computing_resources = 0
                    tasks_tuple_list = edge_tasks_tuple_list[sellers_list[min_index].get_index()]
                    for task_tuple in tasks_tuple_list:
                        if task_tuple[0] == vehicle_index:
                            requested_computing_resources += tasks[task_tuple[1]].get_requested_computing_resources_at_cloud()
                    output_action.set_offloading_decision_of_vehicle_to_cloud_node(
                        client_vehicle_index=vehicle_index,
                        offloading_decision=1,
                    )
                    # Clip computing_resource_decision to valid range to avoid numerical issues
                    offered = output_sellers_list[min_index].get_offered_computing_resources()
                    if offered > 0:
                        decision = np.clip(requested_computing_resources / offered, 0.001, 1.0)
                    else:
                        decision = 1.0
                    output_action.set_computing_resource_decision_of_vehicle_to_cloud_node(
                        client_vehicle_index=vehicle_index,
                        computing_resource_decision=decision,
                    )
    return output_action
