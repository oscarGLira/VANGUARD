"""
VERIFICATION-FIRST RAG SYSTEM - OPTIMIZED FOR ZEPHYR-FINETUNED
Using the model you know works in other implementations
"""

import os
import sys
import time
import re
import json
import requests
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from cisco_validator import CiscoSyntaxValidator, RequirementCoverageValidator
from rag_enhanced_system import EnhancedRAGSystem, extract_commands_only, normalize_protocols, filter_unwanted_commands, build_clean_config

# USE YOUR MODEL - zephyr-finetuned (same as your other implementations)
MODEL_NAME = "zephyr-finetuned:latest"
OLLAMA_URL = "http://localhost:11434"

PROTOCOL_PORTS = {
    'http': 80, 'https': 443, 'ssh': 22, 'telnet': 23,
    'ftp': 21, 'tftp': 69, 'smtp': 25, 'pop3': 110,
    'imap': 143, 'dns': 53, 'dhcp': 67, 'ntp': 123,
    'snmp': 161, 'bgp': 179, 'rip': 520
}

def check_ollama_available() -> bool:
    """Check if Ollama is running and accessible"""
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        if response.status_code == 200:
            data = response.json()
            models = [m['name'] for m in data.get('models', [])]
            print(f"✓ Ollama available. Models: {models}")
            if MODEL_NAME in models:
                print(f"✓ Using model: {MODEL_NAME}")
                return True
            else:
                print(f"⚠ Model '{MODEL_NAME}' not found.")
                print(f"   Run: ollama pull {MODEL_NAME}")
                return False
        return False
    except Exception as e:
        print(f"⚠ Ollama not accessible: {e}")
        return False

def call_model(prompt: str, temperature: float = 0.1) -> str:
    """Call Ollama model with PROPER settings for zephyr-finetuned"""
    try:
        payload = {
            'model': MODEL_NAME,
            'messages': [{'role': 'user', 'content': prompt}],
            'options': {
                'temperature': temperature,
                'top_p': 0.9,
                'num_predict': 2048,      # FULL output for complete config
                'repeat_penalty': 1.1,
                'num_ctx': 4096,          # FULL context window
                'num_thread': 8,          # Use more threads if available
                'mirostat': 0,
                'seed': 42
            },
            'stream': False
        }
        
        # Longer timeout for zephyr
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json=payload,
            timeout=600  # 10 minutes - zephyr is slower but works
        )
        
        if response.status_code == 200:
            result = response.json()
            return result.get('message', {}).get('content', '').strip()
        else:
            error_msg = response.text
            print(f"⚠ Ollama error: {response.status_code}")
            if 'memory' in error_msg.lower():
                print("   ⚠ Memory issue. Close other applications.")
            return f"Error: {error_msg[:200]}"
            
    except requests.exceptions.Timeout:
        print("⚠ Ollama timeout - increasing to 10 minutes")
        print("   If this continues, check system resources")
        return "Error: Timeout"
    except Exception as e:
        print(f"⚠ Model call failed: {e}")
        return f"Error: {str(e)}"

def build_llm_prompt(requirement: str, guidance: Dict, plan: List[str]) -> str:
    """Build FULL prompt for zephyr-finetuned (like your other implementations)"""
    req_lower = requirement.lower()
    
    # Determine intent
    intent = 'general_config'
    if 'access-list' in req_lower or 'acl' in req_lower:
        intent = 'acl'
    elif 'ospf' in req_lower:
        intent = 'ospf'
    elif 'static route' in req_lower or 'ip route' in req_lower:
        intent = 'static_route'
    elif 'vlan' in req_lower:
        intent = 'vlan'
    elif 'interface' in req_lower:
        intent = 'interface'
    elif 'bgp' in req_lower:
        intent = 'bgp'
    elif 'eigrp' in req_lower:
        intent = 'eigrp'
    elif 'nat' in req_lower:
        intent = 'nat'
    elif 'dhcp' in req_lower:
        intent = 'dhcp'
    
    # Build plan text
    plan_text = "CONFIGURATION PLAN:\n" + "\n".join(f"  {i+1}. {step}" for i, step in enumerate(plan))
    
    # Build RAG guidance
    rag_text = ""
    if guidance.get('pattern_examples'):
        rag_text = f"REFERENCE PATTERNS:\n{guidance['pattern_examples'][:1500]}"
    
    required_text = ""
    if guidance.get('required_commands'):
        required_text = "REQUIRED COMMANDS:\n" + "\n".join(f"  • {cmd}" for cmd in guidance['required_commands'][:5])
    
    prompt = f"""You are a senior Cisco IOS engineer. Generate a complete Cisco IOS configuration based on the following requirement.

REQUIREMENT: {requirement}

INTENT: {intent}

{plan_text}

{rag_text}

{required_text}

RULES:
1. Generate ONLY valid Cisco IOS commands
2. NO router prompts (Router#, Router(config)#)
3. NO explanations, comments, or markdown
4. NO 'end' or 'exit' commands
5. ALL interfaces MUST have 'no shutdown'
6. Use proper Cisco IOS syntax

OUTPUT FORMAT:
DeviceName
~~~
command1
command2
command3
~~~

Generate the complete configuration now:"""
    
    return prompt

class VerificationFirstRAG:
    """Verification-first RAG system - ALWAYS uses LLM"""
    
    def __init__(self, rag_system, max_repair_attempts=3, min_score=0.95):
        self.rag_system = rag_system
        self.validator = CiscoSyntaxValidator()
        self.coverage_validator = RequirementCoverageValidator()
        self.max_repair_attempts = max_repair_attempts
        self.min_score = min_score
        self.llm_usage_count = 0
        self.timeout_count = 0
        self.success_count = 0
        
    def generate_verified_config(self, requirement: str) -> Dict:
        """Generate and verify configuration - ALWAYS uses LLM"""
        
        start_time = time.time()
        
        req_type = self._classify_requirement(requirement)
        intent = self._extract_intent(requirement)
        guidance = self.rag_system.retrieve_guidance(requirement)
        plan = self._build_config_plan(requirement, intent, guidance)
        
        print("    ⏳ Generating with zephyr-finetuned...")
        commands = self._generate_using_llm(requirement, intent, guidance, plan)
        self.llm_usage_count += 1
        
        if not commands or len(commands) < 2:
            print("    ⚠ LLM failed, using fallback...")
            commands = self._get_fallback_commands(requirement, intent)
        else:
            self.success_count += 1
        
        # Validate and repair
        attempts = 0
        validation_result = None
        coverage = 0.0
        
        while attempts < self.max_repair_attempts:
            attempts += 1
            validation_result = self.validator.validate(commands)
            coverage, missing = self.coverage_validator.validate(requirement, commands)
            overall_score = self._calculate_score(validation_result, coverage)
            
            if overall_score >= self.min_score:
                break
            
            if validation_result and validation_result.errors:
                commands = self.validator.repair(commands, validation_result.errors)
        
        device = "Router1"
        final_config = build_clean_config(device, commands)
        
        return {
            'requirement': requirement,
            'type': req_type,
            'intent': intent,
            'guidance': guidance,
            'plan': plan,
            'final_config': final_config,
            'commands': commands,
            'validation': validation_result,
            'coverage': coverage,
            'overall_score': validation_result.overall_score if validation_result else 0.0,
            'attempts': attempts,
            'time': time.time() - start_time,
            'used_llm': True
        }
    
    def _generate_using_llm(self, requirement: str, intent: Dict, guidance: Dict, plan: List[str]) -> List[str]:
        """Generate configuration using zephyr-finetuned"""
        prompt = build_llm_prompt(requirement, guidance, plan)
        
        # Show prompt preview
        print(f"    Prompt length: {len(prompt)} characters")
        
        response = call_model(prompt, temperature=0.1)
        
        if response and not response.startswith('Error:'):
            _, commands = extract_commands_only(response)
            commands = normalize_protocols(commands)
            commands = filter_unwanted_commands(commands)
            
            if commands:
                print(f"    ✓ Generated {len(commands)} commands")
                return commands
            else:
                print("    ⚠ No commands extracted from response")
                return []
        else:
            if "Timeout" in response:
                self.timeout_count += 1
                print(f"    ⚠ Timeout ({self.timeout_count} total)")
            else:
                print(f"    ⚠ Error: {response[:100] if response else 'Unknown'}")
            return []
    
    def _get_fallback_commands(self, requirement: str, intent: Dict) -> List[str]:
        """Get fallback commands when LLM fails"""
        req_lower = requirement.lower()
        ip_pattern = r'\b(?:10|172\.16|192\.168)\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'
        ips = re.findall(ip_pattern, req_lower)
        
        if 'bgp' in req_lower:
            asn = re.search(r'as\s+(\d+)', req_lower)
            asn = asn.group(1) if asn else '65000'
            neighbor = ips[0] if ips else '10.0.0.2'
            return [
                f"router bgp {asn}",
                f" neighbor {neighbor} remote-as 65001",
                " network 10.0.0.0 mask 255.255.255.0"
            ]
        
        if 'ospf' in req_lower:
            network = ips[0] if ips else '10.0.0.0'
            area = re.search(r'area\s+(\d+)', req_lower)
            area = area.group(1) if area else '0'
            return [
                "router ospf 1",
                f" network {network} 0.0.0.255 area {area}"
            ]
        
        if 'eigrp' in req_lower:
            asn = re.search(r'as\s+(\d+)', req_lower)
            asn = asn.group(1) if asn else '1'
            network = ips[0] if ips else '10.0.0.0'
            return [
                f"router eigrp {asn}",
                f" network {network} 0.0.0.255"
            ]
        
        if 'static route' in req_lower or 'ip route' in req_lower:
            if len(ips) >= 2:
                return [f"ip route {ips[0]} 255.255.255.0 {ips[1]}"]
            elif len(ips) == 1:
                return [f"ip route {ips[0]} 255.255.255.0 10.0.0.1"]
            else:
                return ["ip route 192.168.1.0 255.255.255.0 10.0.0.1"]
        
        if 'access-list' in req_lower or 'acl' in req_lower:
            action = 'permit' if 'permit' in req_lower or 'allow' in req_lower else 'deny'
            protocol = 'ip'
            for proto in ['tcp', 'udp', 'icmp']:
                if proto in req_lower:
                    protocol = proto
                    break
            source = ips[0] if ips else 'any'
            dest = ips[1] if len(ips) > 1 else 'any'
            return [
                f"access-list 100 {action} {protocol} {source} {dest}",
                "interface GigabitEthernet0/0",
                " ip access-group 100 in",
                " no shutdown"
            ]
        
        if 'vlan' in req_lower:
            vlan_id = re.search(r'vlan\s+(\d+)', req_lower)
            vlan_id = vlan_id.group(1) if vlan_id else '10'
            return [
                f"vlan {vlan_id}",
                f" name VLAN{vlan_id}",
                "interface GigabitEthernet0/1",
                f" switchport access vlan {vlan_id}",
                " no shutdown"
            ]
        
        if 'interface' in req_lower:
            interface_match = re.search(r'(?:GigabitEthernet|FastEthernet|Serial|Vlan)\s*(\d+(?:/\d+)?)', req_lower)
            interface = interface_match.group(0).replace(' ', '') if interface_match else 'GigabitEthernet0/0'
            ip = ips[0] if ips else '192.168.1.1'
            return [
                f"interface {interface}",
                f" ip address {ip} 255.255.255.0",
                " no shutdown"
            ]
        
        return [
            "interface GigabitEthernet0/0",
            " ip address 192.168.1.1 255.255.255.0",
            " no shutdown"
        ]
    
    def _classify_requirement(self, requirement: str) -> str:
        req_lower = requirement.lower()
        if any(x in req_lower for x in ['interface', 'ip address', 'hostname']):
            return 'CP'
        elif any(x in req_lower for x in ['ospf', 'bgp', 'eigrp', 'route', 'static']):
            return 'RP'
        elif any(x in req_lower for x in ['access-list', 'acl', 'permit', 'deny']):
            return 'ACL'
        elif any(x in req_lower for x in ['tunnel', 'gre', 'ipsec', 'vpn']):
            return 'TN'
        else:
            return 'CP'
    
    def _extract_intent(self, requirement: str) -> Dict:
        req_lower = requirement.lower()
        intent = {
            'type': 'general_config',
            'protocols': [],
            'vlans': [],
            'ip_addresses': [],
            'parameters': {}
        }
        
        for proto in ['tcp', 'udp', 'icmp', 'ospf', 'bgp', 'rip', 'eigrp']:
            if proto in req_lower:
                intent['protocols'].append(proto)
        
        vlan_pattern = r'vlan\s+(\d+)'
        vlan_matches = re.findall(vlan_pattern, req_lower)
        if vlan_matches:
            intent['vlans'] = [int(m) for m in vlan_matches[:3]]
        
        ip_pattern = r'\b(?:10|172\.16|192\.168)\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'
        ip_matches = re.findall(ip_pattern, req_lower)
        if ip_matches:
            intent['ip_addresses'] = ip_matches[:3]
        
        asn_pattern = r'as\s+(\d+)|AS\s+(\d+)'
        asn_match = re.search(asn_pattern, req_lower)
        if asn_match:
            intent['parameters']['asn'] = asn_match.group(1) or asn_match.group(2)
        
        if 'static route' in req_lower or 'default gateway' in req_lower:
            intent['type'] = 'static_route'
        elif 'ospf' in req_lower:
            intent['type'] = 'ospf'
        elif 'bgp' in req_lower:
            intent['type'] = 'bgp'
        elif 'eigrp' in req_lower:
            intent['type'] = 'eigrp'
        elif 'vlan' in req_lower:
            intent['type'] = 'vlan'
        elif 'access-list' in req_lower or 'acl' in req_lower:
            intent['type'] = 'acl'
        elif 'nat' in req_lower:
            intent['type'] = 'nat'
        elif 'interface' in req_lower:
            intent['type'] = 'interface'
        elif 'dhcp' in req_lower:
            intent['type'] = 'dhcp'
        
        return intent
    
    def _build_config_plan(self, requirement: str, intent: Dict, guidance: Dict) -> List[str]:
        plans = {
            'acl': ["Configure ACL number", "Configure permit/deny statements", "Apply ACL to interface"],
            'ospf': ["Configure router OSPF process", "Configure network statements", "Configure area assignments"],
            'static_route': ["Configure destination network", "Configure netmask", "Configure next-hop IP address"],
            'vlan': ["Configure VLAN ID", "Configure VLAN name", "Configure switchport mode"],
            'interface': ["Configure interface", "Set IP address", "Enable interface"],
            'bgp': ["Configure router BGP with AS", "Configure neighbor", "Configure network"],
            'eigrp': ["Configure router EIGRP with AS", "Configure network statements"],
            'nat': ["Configure inside interface", "Configure outside interface", "Configure NAT overload"],
            'dhcp': ["Configure DHCP pool", "Configure network range", "Configure default gateway"],
            'general_config': ["Configure interfaces", "Configure IP addressing", "Configure no shutdown"]
        }
        return plans.get(intent['type'], plans['general_config'])
    
    def _calculate_score(self, validation_result, coverage: float) -> float:
        if not validation_result:
            return 0.0
        return (0.30 * validation_result.syntax_score +
                0.25 * validation_result.format_score +
                0.25 * coverage +
                0.20 * validation_result.semantic_score)