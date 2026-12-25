"""
STRUCTURED PARSER - Extracts structured parameters from requirements
Uses LLM to parse requirements into structured JSON
"""

import json
import re
from typing import Dict, List, Optional, Tuple

def parse_with_llm(requirement: str) -> Dict:
    """
    Parse requirement using LLM to extract structured parameters.
    This is the ONLY LLM call - it extracts parameters, not generates commands.
    """
    
    # Build the parsing prompt
    prompt = f"""Extract structured parameters from this network requirement.

REQUIREMENT: {requirement}

Extract the following information as JSON:
- intent_type: (ospf, bgp, eigrp, static_route, acl, interface, vlan, nat, dhcp, ipsec, qos, general)
- parameters: (extract all relevant parameters)

Example for OSPF:
Input: "Configure OSPF on router R1 with network 10.0.0.0/24 in area 0"
Output: {{"intent_type": "ospf", "parameters": {{"process": "1", "networks": [{{"network": "10.0.0.0", "area": "0"}}]}}}}

Example for ACL:
Input: "Configure ACL 100 to permit HTTP traffic from any to any"
Output: {{"intent_type": "acl", "parameters": {{"number": "100", "action": "permit", "protocol": "tcp", "source": "any", "dest": "any", "port": "80"}}}}

Example for Static Route:
Input: "Configure static route to 192.168.1.0/24 via 10.0.0.1"
Output: {{"intent_type": "static_route", "parameters": {{"network": "192.168.1.0", "mask": "255.255.255.0", "next_hop": "10.0.0.1"}}}}

Example for VLAN:
Input: "Configure VLAN 10 with name SALES"
Output: {{"intent_type": "vlan", "parameters": {{"id": "10", "name": "SALES"}}}}

Example for Interface:
Input: "Configure interface GigabitEthernet0/0 with IP 192.168.1.1/24"
Output: {{"intent_type": "interface", "parameters": {{"interface": "GigabitEthernet0/0", "ip": "192.168.1.1", "mask": "255.255.255.0"}}}}

Example for BGP:
Input: "Configure BGP with AS 65000 and neighbor 10.0.0.2 remote-as 65001"
Output: {{"intent_type": "bgp", "parameters": {{"asn": "65000", "neighbors": [{{"ip": "10.0.0.2", "remote_as": "65001"}}]}}}}

Example for NAT:
Input: "Configure NAT overload on interface GigabitEthernet0/1"
Output: {{"intent_type": "nat", "parameters": {{"outside_interface": "GigabitEthernet0/1", "acl": "1"}}}}

Example for IPsec:
Input: "Configure IPsec VPN between Router1 and Router4"
Output: {{"intent_type": "ipsec", "parameters": {{"peer": "10.0.0.4", "interface": "GigabitEthernet0/0"}}}}

Output ONLY valid JSON, no other text:"""
    
    # Call LLM (zephyr-finetuned)
    response = call_llm(prompt, temperature=0.1)
    
    # Try to parse JSON
    try:
        # Extract JSON from response
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            if 'parameters' in data:
                return data
    except:
        pass
    
    # Fallback: use rule-based extraction
    return extract_parameters_rule_based(requirement)

def extract_parameters_rule_based(requirement: str) -> Dict:
    """Fallback: Extract parameters using regex rules"""
    req_lower = requirement.lower()
    
    # Detect intent type
    intent_type = detect_intent(req_lower)
    
    params = {}
    
    # Extract IP addresses
    ip_pattern = r'\b(?:10|172\.16|192\.168|203\.0\.113|192\.0\.2)\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'
    ips = re.findall(ip_pattern, requirement)
    
    # Extract VLANs
    vlan_pattern = r'vlan\s+(\d+)'
    vlan_matches = re.findall(vlan_pattern, req_lower)
    
    # Extract AS numbers
    asn_pattern = r'as\s+(\d+)'
    asn_matches = re.findall(asn_pattern, req_lower)
    
    # Extract interfaces
    iface_pattern = r'(?:GigabitEthernet|FastEthernet|Serial|Vlan)\s*(\d+(?:/\d+)?)'
    iface_matches = re.findall(iface_pattern, req_lower)
    
    # Extract areas
    area_pattern = r'area\s+(\d+)'
    area_matches = re.findall(area_pattern, req_lower)
    
    # Extract ports
    port_pattern = r'port\s+(\d+)|eq\s+(\d+)'
    port_matches = re.findall(port_pattern, req_lower)
    
    # Extract protocol
    protocol = None
    for proto in ['tcp', 'udp', 'icmp', 'ospf', 'bgp', 'eigrp', 'rip']:
        if proto in req_lower:
            protocol = proto
            break
    
    # Build parameters based on intent
    if intent_type == 'ospf':
        params['networks'] = [{'network': ips[0] if ips else '10.0.0.0', 'area': area_matches[0] if area_matches else '0'}]
        params['process'] = '1'
        if iface_matches:
            params['passive_interfaces'] = [f'GigabitEthernet{i}' if not i.startswith('GigabitEthernet') else i for i in iface_matches]
    
    elif intent_type == 'static_route':
        if len(ips) >= 2:
            params['network'] = ips[0]
            params['next_hop'] = ips[1]
        else:
            params['network'] = '192.168.1.0'
            params['next_hop'] = '10.0.0.1'
        params['mask'] = '255.255.255.0'
    
    elif intent_type == 'acl':
        params['number'] = '100'
        params['action'] = 'permit' if 'permit' in req_lower or 'allow' in req_lower else 'deny'
        params['protocol'] = protocol if protocol else 'ip'
        params['source'] = ips[0] if ips else 'any'
        params['dest'] = ips[1] if len(ips) > 1 else 'any'
        if port_matches:
            params['port'] = port_matches[0][0] or port_matches[0][1]
        elif 'http' in req_lower:
            params['port'] = '80'
        elif 'https' in req_lower:
            params['port'] = '443'
        elif 'ssh' in req_lower:
            params['port'] = '22'
        elif 'telnet' in req_lower:
            params['port'] = '23'
        elif 'ftp' in req_lower:
            params['port'] = '21'
        elif 'dns' in req_lower:
            params['port'] = '53'
        elif 'smtp' in req_lower:
            params['port'] = '25'
        elif 'snmp' in req_lower:
            params['port'] = '161'
    
    elif intent_type == 'bgp':
        params['asn'] = asn_matches[0] if asn_matches else '65000'
        params['neighbors'] = [{'ip': ips[0] if ips else '10.0.0.2', 'remote_as': '65001'}]
    
    elif intent_type == 'vlan':
        params['id'] = vlan_matches[0] if vlan_matches else '10'
        params['name'] = f'VLAN{params["id"]}'
    
    elif intent_type == 'interface':
        params['interface'] = iface_matches[0] if iface_matches else 'GigabitEthernet0/0'
        params['ip'] = ips[0] if ips else '192.168.1.1'
        params['mask'] = '255.255.255.0'
    
    elif intent_type == 'nat':
        if iface_matches:
            params['outside_interface'] = iface_matches[0]
        params['acl'] = '1'
    
    elif intent_type == 'ipsec':
        params['interface'] = iface_matches[0] if iface_matches else 'GigabitEthernet0/0'
        params['peer'] = ips[0] if ips else '10.0.0.4'
        params['encryption'] = 'aes 192'
        params['hash'] = 'sha'
        params['group'] = '2'
    
    elif intent_type == 'dhcp':
        params['pool'] = 'DHCP_POOL'
        if ips:
            params['network'] = f"{ips[0].rsplit('.', 1)[0]}.0"
            params['mask'] = '255.255.255.0'
            params['gateway'] = ips[0]
        if len(ips) > 1:
            params['dns'] = ips[1]
    
    elif intent_type == 'qos':
        if iface_matches:
            params['interface'] = iface_matches[0]
        params['policy'] = 'QOS_POLICY'
        params['rate'] = '1000000'
        params['burst'] = '2000'
    
    return {'intent_type': intent_type, 'parameters': params}

def detect_intent(req_lower: str) -> str:
    """Detect intent from requirement text"""
    if 'ospf' in req_lower:
        return 'ospf'
    elif 'bgp' in req_lower:
        return 'bgp'
    elif 'eigrp' in req_lower:
        return 'eigrp'
    elif 'static route' in req_lower or 'ip route' in req_lower:
        return 'static_route'
    elif 'access-list' in req_lower or 'acl' in req_lower:
        return 'acl'
    elif 'vlan' in req_lower:
        return 'vlan'
    elif 'nat' in req_lower:
        return 'nat'
    elif 'dhcp' in req_lower:
        return 'dhcp'
    elif 'ipsec' in req_lower or 'vpn' in req_lower or 'tunnel' in req_lower:
        return 'ipsec'
    elif 'qos' in req_lower or 'quality' in req_lower or 'priority' in req_lower:
        return 'qos'
    elif 'interface' in req_lower:
        return 'interface'
    else:
        return 'interface'

def call_llm(prompt: str, temperature: float = 0.1) -> str:
    """Call Ollama with zephyr-finetuned"""
    import requests
    import json
    
    try:
        payload = {
            'model': 'zephyr-finetuned:latest',
            'messages': [{'role': 'user', 'content': prompt}],
            'options': {
                'temperature': temperature,
                'top_p': 0.9,
                'num_predict': 1024,
                'repeat_penalty': 1.1,
                'num_ctx': 2048
            },
            'stream': False
        }
        
        response = requests.post(
            'http://localhost:11434/api/chat',
            json=payload,
            timeout=120
        )
        
        if response.status_code == 200:
            result = response.json()
            return result.get('message', {}).get('content', '').strip()
        else:
            return '{"intent_type": "general", "parameters": {}}'
    except:
        return '{"intent_type": "general", "parameters": {}}'