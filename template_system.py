"""
TEMPLATE SYSTEM FOR CISCO CONFIGURATIONS
Contains valid Cisco command templates for all configuration types
"""

from typing import List, Dict, Optional, Tuple
import re

# ==================== CISCO COMMAND TEMPLATES ====================

class CiscoTemplates:
    """Collection of valid Cisco IOS command templates"""
    
    # OSPF Templates
    OSPF_TEMPLATES = {
        'router': 'router ospf {process}',
        'network': 'network {network} 0.0.0.255 area {area}',
        'passive_interface': 'passive-interface {interface}',
        'redistribute': 'redistribute {protocol} metric {metric}',
        'default_information': 'default-information originate',
        'priority': 'ip ospf priority {priority}',
        'cost': 'ip ospf cost {cost}'
    }
    
    # BGP Templates
    BGP_TEMPLATES = {
        'router': 'router bgp {asn}',
        'neighbor': 'neighbor {ip} remote-as {remote_as}',
        'network': 'network {network} mask {mask}',
        'no_auto_summary': 'no auto-summary',
        'synchronization': 'no synchronization'
    }
    
    # EIGRP Templates
    EIGRP_TEMPLATES = {
        'router': 'router eigrp {asn}',
        'network': 'network {network} 0.0.0.255',
        'no_auto_summary': 'no auto-summary'
    }
    
    # Static Route Templates
    STATIC_ROUTE_TEMPLATES = {
        'ip_route': 'ip route {network} {mask} {next_hop}',
        'default_route': 'ip route 0.0.0.0 0.0.0.0 {next_hop}'
    }
    
    # ACL Templates
    ACL_TEMPLATES = {
        'numbered': 'access-list {number} {action} {protocol} {source} {dest} {port}',
        'numbered_extended': 'access-list {number} {action} {protocol} {source} {dest} eq {port}',
        'named': 'ip access-list extended {name}',
        'named_permit': ' {action} {protocol} {source} {dest} eq {port}',
        'apply_in': 'interface {interface}\n ip access-group {number} in',
        'apply_out': 'interface {interface}\n ip access-group {number} out'
    }
    
    # Interface Templates
    INTERFACE_TEMPLATES = {
        'config': 'interface {interface}',
        'ip_address': ' ip address {ip} {mask}',
        'no_shutdown': ' no shutdown',
        'description': ' description {description}',
        'vlan': ' switchport access vlan {vlan}'
    }
    
    # VLAN Templates
    VLAN_TEMPLATES = {
        'create': 'vlan {id}',
        'name': ' name {name}',
        'interface_vlan': 'interface vlan {id}',
        'ip_address': ' ip address {ip} {mask}',
        'no_shutdown': ' no shutdown'
    }
    
    # NAT Templates
    NAT_TEMPLATES = {
        'inside': 'ip nat inside',
        'outside': 'ip nat outside',
        'inside_source': 'ip nat inside source list {acl} interface {interface} overload',
        'static': 'ip nat inside source static {local} {global}'
    }
    
    # QoS Templates
    QOS_TEMPLATES = {
        'class_map': 'class-map match-any {name}',
        'match': ' match {criteria}',
        'policy_map': 'policy-map {name}',
        'class': ' class {name}',
        'police': '  police {rate} {burst} conform-action transmit exceed-action drop',
        'service_policy': 'service-policy {policy}',
        'priority': '  priority {bandwidth}'
    }
    
    # VPN/IPSEC Templates
    IPSEC_TEMPLATES = {
        'isakmp_policy': 'crypto isakmp policy {priority}',
        'encryption': ' encryption {algorithm}',
        'hash': ' hash {algorithm}',
        'authentication': ' authentication pre-share',
        'group': ' group {group}',
        'transform_set': 'crypto ipsec transform-set {name} {encryption} {hash}',
        'crypto_map': 'crypto map {name} {seq} ipsec-isakmp',
        'match_address': ' match address {acl}',
        'set_peer': ' set peer {ip}',
        'set_transform': ' set transform-set {name}',
        'interface_map': 'interface {interface}\n crypto map {name}'
    }
    
    # DHCP Templates
    DHCP_TEMPLATES = {
        'pool': 'ip dhcp pool {name}',
        'network': ' network {network} {mask}',
        'default_router': ' default-router {gateway}',
        'dns_server': ' dns-server {dns}',
        'domain_name': ' domain-name {domain}',
        'lease': ' lease {days} {hours} {minutes}',
        'excluded': 'ip dhcp excluded-address {start} {end}'
    }
    
    # SNMP Templates
    SNMP_TEMPLATES = {
        'community': 'snmp-server community {community} {access}',
        'location': 'snmp-server location {location}',
        'contact': 'snmp-server contact {contact}',
        'trap': 'snmp-server enable traps',
        'host': 'snmp-server host {ip} {community}'
    }

# ==================== TEMPLATE FUNCTIONS ====================

def get_ospf_config(params: Dict) -> List[str]:
    """Generate OSPF configuration from parameters"""
    commands = []
    
    process = params.get('process', '1')
    commands.append(CiscoTemplates.OSPF_TEMPLATES['router'].format(process=process))
    
    if params.get('networks'):
        for net in params['networks']:
            if isinstance(net, dict):
                network = net.get('network', '10.0.0.0')
                area = net.get('area', '0')
                commands.append(CiscoTemplates.OSPF_TEMPLATES['network'].format(
                    network=network, area=area
                ))
    else:
        network = params.get('network', '10.0.0.0')
        area = params.get('area', '0')
        commands.append(CiscoTemplates.OSPF_TEMPLATES['network'].format(
            network=network, area=area
        ))
    
    if params.get('passive_interfaces'):
        for iface in params['passive_interfaces']:
            commands.append(CiscoTemplates.OSPF_TEMPLATES['passive_interface'].format(
                interface=iface
            ))
    
    if params.get('priority'):
        commands.append(CiscoTemplates.OSPF_TEMPLATES['priority'].format(
            priority=params['priority']
        ))
    
    return commands

def get_bgp_config(params: Dict) -> List[str]:
    """Generate BGP configuration from parameters"""
    commands = []
    
    asn = params.get('asn', '65000')
    commands.append(CiscoTemplates.BGP_TEMPLATES['router'].format(asn=asn))
    commands.append(CiscoTemplates.BGP_TEMPLATES['no_auto_summary'])
    commands.append(CiscoTemplates.BGP_TEMPLATES['synchronization'])
    
    if params.get('neighbors'):
        for neighbor in params['neighbors']:
            ip = neighbor.get('ip', '10.0.0.2')
            remote_as = neighbor.get('remote_as', '65001')
            commands.append(CiscoTemplates.BGP_TEMPLATES['neighbor'].format(
                ip=ip, remote_as=remote_as
            ))
    
    if params.get('networks'):
        for net in params['networks']:
            network = net.get('network', '10.0.0.0')
            mask = net.get('mask', '255.255.255.0')
            commands.append(CiscoTemplates.BGP_TEMPLATES['network'].format(
                network=network, mask=mask
            ))
    
    return commands

def get_eigrp_config(params: Dict) -> List[str]:
    """Generate EIGRP configuration from parameters"""
    commands = []
    
    asn = params.get('asn', '1')
    commands.append(CiscoTemplates.EIGRP_TEMPLATES['router'].format(asn=asn))
    commands.append(CiscoTemplates.EIGRP_TEMPLATES['no_auto_summary'])
    
    if params.get('networks'):
        for net in params['networks']:
            if isinstance(net, dict):
                network = net.get('network', '10.0.0.0')
            else:
                network = net
            commands.append(CiscoTemplates.EIGRP_TEMPLATES['network'].format(network=network))
    else:
        network = params.get('network', '10.0.0.0')
        commands.append(CiscoTemplates.EIGRP_TEMPLATES['network'].format(network=network))
    
    return commands

def get_static_route_config(params: Dict) -> List[str]:
    """Generate static route configuration from parameters"""
    network = params.get('network', '192.168.1.0')
    mask = params.get('mask', '255.255.255.0')
    next_hop = params.get('next_hop', '10.0.0.1')
    
    if network == '0.0.0.0' or params.get('default', False):
        return [CiscoTemplates.STATIC_ROUTE_TEMPLATES['default_route'].format(next_hop=next_hop)]
    
    return [CiscoTemplates.STATIC_ROUTE_TEMPLATES['ip_route'].format(
        network=network, mask=mask, next_hop=next_hop
    )]

def get_acl_config(params: Dict) -> List[str]:
    """Generate ACL configuration from parameters"""
    commands = []
    
    acl_type = params.get('type', 'numbered')
    action = params.get('action', 'permit')
    protocol = params.get('protocol', 'ip')
    source = params.get('source', 'any')
    dest = params.get('dest', 'any')
    port = params.get('port', '')
    
    if acl_type == 'numbered':
        number = params.get('number', '100')
        if port and protocol in ['tcp', 'udp']:
            commands.append(CiscoTemplates.ACL_TEMPLATES['numbered_extended'].format(
                number=number, action=action, protocol=protocol,
                source=source, dest=dest, port=f"eq {port}"
            ))
        else:
            commands.append(CiscoTemplates.ACL_TEMPLATES['numbered'].format(
                number=number, action=action, protocol=protocol,
                source=source, dest=dest, port=''
            ))
    else:
        name = params.get('name', 'ACL_NAME')
        commands.append(CiscoTemplates.ACL_TEMPLATES['named'].format(name=name))
        commands.append(CiscoTemplates.ACL_TEMPLATES['named_permit'].format(
            action=action, protocol=protocol,
            source=source, dest=dest, port=f"eq {port}" if port else ''
        ))
    
    if params.get('interface'):
        iface = params['interface']
        number = params.get('number', '100')
        direction = params.get('direction', 'in')
        if direction == 'in':
            commands.append(CiscoTemplates.ACL_TEMPLATES['apply_in'].format(
                interface=iface, number=number
            ))
        else:
            commands.append(CiscoTemplates.ACL_TEMPLATES['apply_out'].format(
                interface=iface, number=number
            ))
    
    return commands

def get_interface_config(params: Dict) -> List[str]:
    """Generate interface configuration from parameters"""
    commands = []
    
    iface = params.get('interface', 'GigabitEthernet0/0')
    commands.append(CiscoTemplates.INTERFACE_TEMPLATES['config'].format(interface=iface))
    
    if params.get('ip') and params.get('mask'):
        commands.append(CiscoTemplates.INTERFACE_TEMPLATES['ip_address'].format(
            ip=params['ip'], mask=params['mask']
        ))
    
    if params.get('description'):
        commands.append(CiscoTemplates.INTERFACE_TEMPLATES['description'].format(
            description=params['description']
        ))
    
    if params.get('vlan'):
        commands.append(CiscoTemplates.INTERFACE_TEMPLATES['vlan'].format(
            vlan=params['vlan']
        ))
    
    commands.append(CiscoTemplates.INTERFACE_TEMPLATES['no_shutdown'])
    
    return commands

def get_vlan_config(params: Dict) -> List[str]:
    """Generate VLAN configuration from parameters"""
    commands = []
    
    vlan_id = params.get('id', '10')
    commands.append(CiscoTemplates.VLAN_TEMPLATES['create'].format(id=vlan_id))
    
    if params.get('name'):
        commands.append(CiscoTemplates.VLAN_TEMPLATES['name'].format(name=params['name']))
    
    if params.get('ip') and params.get('mask'):
        commands.append(CiscoTemplates.VLAN_TEMPLATES['interface_vlan'].format(id=vlan_id))
        commands.append(CiscoTemplates.VLAN_TEMPLATES['ip_address'].format(
            ip=params['ip'], mask=params['mask']
        ))
        commands.append(CiscoTemplates.VLAN_TEMPLATES['no_shutdown'])
    
    return commands

def get_nat_config(params: Dict) -> List[str]:
    """Generate NAT configuration from parameters"""
    commands = []
    
    if params.get('inside_interfaces'):
        for iface in params['inside_interfaces']:
            commands.append(f"interface {iface}")
            commands.append(CiscoTemplates.NAT_TEMPLATES['inside'])
            commands.append(CiscoTemplates.INTERFACE_TEMPLATES['no_shutdown'])
    
    if params.get('outside_interfaces'):
        for iface in params['outside_interfaces']:
            commands.append(f"interface {iface}")
            commands.append(CiscoTemplates.NAT_TEMPLATES['outside'])
            commands.append(CiscoTemplates.INTERFACE_TEMPLATES['no_shutdown'])
    
    if params.get('acl') and params.get('outside_interface'):
        commands.append(CiscoTemplates.NAT_TEMPLATES['inside_source'].format(
            acl=params['acl'],
            interface=params['outside_interface']
        ))
    
    if params.get('local') and params.get('global'):
        commands.append(CiscoTemplates.NAT_TEMPLATES['static'].format(
            local=params['local'],
            global=params['global']
        ))
    
    return commands

def get_dhcp_config(params: Dict) -> List[str]:
    """Generate DHCP configuration from parameters"""
    commands = []
    
    pool_name = params.get('pool', 'DHCP_POOL')
    commands.append(CiscoTemplates.DHCP_TEMPLATES['pool'].format(name=pool_name))
    
    if params.get('network') and params.get('mask'):
        commands.append(CiscoTemplates.DHCP_TEMPLATES['network'].format(
            network=params['network'], mask=params['mask']
        ))
    
    if params.get('gateway'):
        commands.append(CiscoTemplates.DHCP_TEMPLATES['default_router'].format(
            gateway=params['gateway']
        ))
    
    if params.get('dns'):
        commands.append(CiscoTemplates.DHCP_TEMPLATES['dns_server'].format(
            dns=params['dns']
        ))
    
    if params.get('domain'):
        commands.append(CiscoTemplates.DHCP_TEMPLATES['domain_name'].format(
            domain=params['domain']
        ))
    
    if params.get('excluded_start') and params.get('excluded_end'):
        commands.append(CiscoTemplates.DHCP_TEMPLATES['excluded'].format(
            start=params['excluded_start'],
            end=params['excluded_end']
        ))
    
    return commands

def get_ipsec_config(params: Dict) -> List[str]:
    """Generate IPSEC VPN configuration from parameters"""
    commands = []
    
    # ISAKMP Policy
    priority = params.get('priority', '1')
    commands.append(CiscoTemplates.IPSEC_TEMPLATES['isakmp_policy'].format(priority=priority))
    
    encryption = params.get('encryption', 'aes 192')
    commands.append(CiscoTemplates.IPSEC_TEMPLATES['encryption'].format(algorithm=encryption))
    
    hash_algo = params.get('hash', 'sha')
    commands.append(CiscoTemplates.IPSEC_TEMPLATES['hash'].format(algorithm=hash_algo))
    
    commands.append(CiscoTemplates.IPSEC_TEMPLATES['authentication'])
    
    group = params.get('group', '2')
    commands.append(CiscoTemplates.IPSEC_TEMPLATES['group'].format(group=group))
    
    # Transform Set
    transform_name = params.get('transform_name', 'TS1')
    enc = params.get('encryption', 'esp-aes 192')
    h = params.get('hash', 'esp-sha-hmac')
    commands.append(CiscoTemplates.IPSEC_TEMPLATES['transform_set'].format(
        name=transform_name, encryption=enc, hash=h
    ))
    
    # Crypto Map
    map_name = params.get('map_name', 'CMAP')
    seq = params.get('seq', '10')
    commands.append(CiscoTemplates.IPSEC_TEMPLATES['crypto_map'].format(
        name=map_name, seq=seq
    ))
    
    if params.get('peer'):
        commands.append(CryptoMapTemplates.SET_PEER.format(ip=params['peer']))
    
    commands.append(CiscoTemplates.IPSEC_TEMPLATES['set_transform'].format(name=transform_name))
    
    # Apply to interface
    if params.get('interface'):
        commands.append(CiscoTemplates.IPSEC_TEMPLATES['interface_map'].format(
            interface=params['interface'], name=map_name
        ))
    
    return commands

# ==================== TEMPLATE DISPATCHER ====================

def get_config_from_template(intent_type: str, params: Dict) -> List[str]:
    """Main dispatcher - returns commands for the given intent type"""
    
    intent_type = intent_type.lower()
    
    dispatcher = {
        'ospf': get_ospf_config,
        'bgp': get_bgp_config,
        'eigrp': get_eigrp_config,
        'static_route': get_static_route_config,
        'acl': get_acl_config,
        'interface': get_interface_config,
        'vlan': get_vlan_config,
        'nat': get_nat_config,
        'dhcp': get_dhcp_config,
        'ipsec': get_ipsec_config,
        'tunnel': get_ipsec_config,  # Use IPsec templates for tunnels
        'vpn': get_ipsec_config
    }
    
    if intent_type in dispatcher:
        return dispatcher[intent_type](params)
    else:
        # Default: interface config
        return get_interface_config(params)