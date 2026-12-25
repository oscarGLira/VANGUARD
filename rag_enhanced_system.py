"""
ENHANCED RAG SYSTEM WITH METADATA
Loads and uses verified dataset with rich metadata
"""

import os
import sys
import pandas as pd
import numpy as np
import faiss
import json
import re
from typing import List, Dict, Optional, Tuple
from collections import Counter
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings('ignore')

EMBEDDING_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
TOP_K = 5

PROTOCOL_MAP = {
    "http": "tcp eq 80", "https": "tcp eq 443", "ssh": "tcp eq 22",
    "telnet": "tcp eq 23", "ftp": "tcp eq 21", "tftp": "udp eq 69",
    "smtp": "tcp eq 25", "pop3": "tcp eq 110", "imap": "tcp eq 143",
    "dns": "udp eq 53", "dhcp": "udp eq 67", "ntp": "udp eq 123",
    "snmp": "udp eq 161", "syslog": "udp eq 514", "bgp": "tcp eq 179",
    "rip": "udp eq 520", "ospf": "ospf", "ipsec": "esp", "gre": "gre"
}

def extract_commands_only(text: str) -> Tuple[str, List[str]]:
    """Extract device name and commands from text"""
    if not text or text.startswith('Error') or text is None:
        return "Router", []
    
    device = "Router"
    commands = []
    
    for line in text.split('\n'):
        line = line.strip()
        if not line:
            continue
        if line.startswith('~~~'):
            continue
        
        if re.match(r'^[A-Za-z][A-Za-z0-9_-]{1,20}$', line):
            if not any(line.lower().startswith(kw) for kw in ['access', 'interface', 'ip', 'router', 'vlan']):
                device = line
                continue
        
        garbage_patterns = [
            r'[#>]', r'\(config', r'^\s*exit\s*$', r'^\s*end\s*$',
            r'^\s*enable\s*$', r'^\s*configure\s*$', r'^\s*[0-9]+\.',
            r'quality of service', r'police rate', r'service-policy',
            r'bandwidth', r'priority', r'class-map', r'policy-map'
        ]
        
        skip = False
        for pattern in garbage_patterns:
            if re.search(pattern, line, re.IGNORECASE):
                skip = True
                break
        
        if skip:
            continue
        
        line = re.sub(r'^[A-Za-z0-9_-]+[#>]\s*', '', line)
        line = re.sub(r'^\(config[^)]*\)\s*', '', line)
        
        valid_starts = [
            'access-list', 'ip', 'interface', 'router', 'vlan', 
            'no shutdown', 'shutdown', 'description', 'name', 
            'network', 'area', 'neighbor', 'ip route', 
            'ip default-gateway', 'ip nat', 'ip access-group',
            'crypto', 'snmp-server', 'logging', 'ntp', 'aaa'
        ]
        
        if any(line.lower().startswith(start) for start in valid_starts):
            commands.append(line)
    
    seen = set()
    unique_commands = []
    for cmd in commands:
        cmd_lower = cmd.lower()
        if cmd_lower not in seen:
            seen.add(cmd_lower)
            unique_commands.append(cmd)
    
    return device, unique_commands

def normalize_protocols(commands: List[str]) -> List[str]:
    """Normalize protocol references in commands"""
    if not commands:
        return []
    
    normalized = []
    
    for cmd in commands:
        if not cmd:
            continue
        
        cmd_lower = cmd.lower()
        
        for proto, replacement in PROTOCOL_MAP.items():
            eq_pattern = rf'eq\s+{proto}\b'
            if re.search(eq_pattern, cmd_lower):
                port = replacement.split()[-1]
                cmd = re.sub(eq_pattern, f'eq {port}', cmd, flags=re.IGNORECASE)
        
        for proto, replacement in PROTOCOL_MAP.items():
            proto_pattern = rf'^(permit|deny)\s+{proto}\b'
            if re.search(proto_pattern, cmd_lower):
                cmd = re.sub(proto_pattern, rf'\1 {replacement}', cmd, flags=re.IGNORECASE)
                break
        
        if 'access-list' in cmd_lower:
            cmd = fix_acl_structure(cmd)
        
        normalized.append(cmd)
    
    return normalized

def fix_acl_structure(cmd: str) -> str:
    """Fix ACL syntax"""
    if not cmd:
        return cmd
    
    match = re.match(r'access-list\s+(\d+)\s+(permit|deny)\s+(.+)', cmd, re.IGNORECASE)
    if not match:
        return cmd

    acl_num, action, rest = match.groups()
    parts = rest.split()
    
    if len(parts) < 2:
        return cmd
    
    protocol = parts[0]
    
    if 'eq' in parts:
        eq_index = parts.index('eq')
        if eq_index < 2:
            port = parts[eq_index + 1] if eq_index + 1 < len(parts) else '80'
            return f"access-list {acl_num} {action} {protocol} any any eq {port}"
    
    if 'any' not in rest:
        if 'eq' in parts:
            eq_index = parts.index('eq')
            port = parts[eq_index + 1] if eq_index + 1 < len(parts) else '80'
            return f"access-list {acl_num} {action} {protocol} any any eq {port}"
        else:
            return f"access-list {acl_num} {action} {protocol} any any"
    
    return cmd

def filter_unwanted_commands(commands: List[str]) -> List[str]:
    """Remove unwanted commands"""
    unwanted = [
        'end', 'exit', 'quit', 'enable', 'configure', 'config',
        'ip cef', 'cef', 'line vty', 'transport input', 'login', 
        'password', 'ip domain-name', 'crypto key', 'ip ssh',
        'banner', 'service password-encryption'
    ]
    
    filtered = []
    for cmd in commands:
        cmd_lower = cmd.lower().strip()
        if cmd_lower in unwanted:
            continue
        skip = False
        for uw in unwanted:
            if cmd_lower.startswith(uw):
                skip = True
                break
        if skip:
            continue
        filtered.append(cmd)
    
    return filtered

def build_clean_config(device: str, commands: List[str]) -> str:
    """Build clean configuration with proper format"""
    if not commands:
        commands = ["! No valid commands generated"]
    
    formatted = []
    in_interface = False
    
    for cmd in commands:
        if not cmd:
            continue
        if cmd.startswith("interface"):
            in_interface = True
            formatted.append(cmd)
            continue
        if in_interface:
            if cmd.startswith("interface"):
                formatted.append(cmd)
            else:
                formatted.append(" " + cmd)
        else:
            formatted.append(cmd)
    
    return f"{device}\n~~~\n" + "\n".join(formatted) + "\n~~~"

class EnhancedIntentExtractor:
    """Extract intent from dataset metadata"""
    
    @staticmethod
    def _safe_str(value) -> str:
        if pd.isna(value) or value is None:
            return ''
        return str(value)
    
    @staticmethod
    def _safe_split(value, delimiter='; ') -> List[str]:
        if pd.isna(value) or value is None:
            return []
        str_value = str(value)
        if not str_value or str_value.lower() in ['nan', 'null', '']:
            return []
        return str_value.split(delimiter)
    
    @staticmethod
    def extract_from_metadata(row: pd.Series) -> Dict:
        params = row.get('parameters', '{}')
        if pd.isna(params) or params is None:
            params = '{}'
        elif isinstance(params, str):
            try:
                params = json.loads(params)
            except:
                params = {}
        elif not isinstance(params, dict):
            params = {}
        
        return {
            'intent': EnhancedIntentExtractor._safe_str(row.get('goal_intent', 'general')),
            'category': EnhancedIntentExtractor._safe_str(row.get('goal_category', 'general')),
            'complexity': EnhancedIntentExtractor._safe_str(row.get('goal_complexity', 'unknown')),
            'confidence': float(row.get('goal_confidence', 0.5)) if not pd.isna(row.get('goal_confidence')) else 0.5,
            'parameters': params,
            'required_commands': EnhancedIntentExtractor._safe_split(row.get('required_commands', ''), '; '),
            'verification_commands': EnhancedIntentExtractor._safe_split(row.get('verification_commands', ''), '; '),
            'device_type': EnhancedIntentExtractor._safe_str(row.get('device_type', 'router')),
            'is_valid': bool(row.get('is_valid', False)) if not pd.isna(row.get('is_valid')) else False
        }
    
    @staticmethod
    def get_command_template(intent: str, device_type: str = 'router') -> List[str]:
        templates = {
            'static_route': {
                'router': ['ip route <network> <mask> <next-hop>'],
                'firewall': ['route <interface> <network> <mask> <next-hop>']
            },
            'ospf': {
                'router': ['router ospf <process>', 'network <network> <wildcard> area <area>']
            },
            'bgp': {
                'router': ['router bgp <asn>', 'neighbor <ip> remote-as <remote_as>', 'network <network> mask <mask>']
            },
            'vlan': {
                'switch': ['vlan <id>', 'name <name>']
            },
            'acl': {
                'router': ['access-list <number> <action> <protocol> <source> <dest> eq <port>'],
                'firewall': ['access-list <name> extended <action> <protocol> <source> <dest>']
            },
            'nat': {
                'router': ['ip nat inside source list <acl> interface <interface> overload', 'ip nat inside', 'ip nat outside']
            },
            'general_config': {
                'router': ['interface <interface>', ' ip address <ip> <mask>', ' no shutdown']
            }
        }
        
        device_templates = templates.get(intent, templates.get('general_config', {}))
        return device_templates.get(device_type, device_templates.get('router', ['! No template available']))

class EnhancedRAGSystem:
    """RAG system with vector database and metadata"""
    
    def __init__(self, dataset_path: str):
        print("Initializing Enhanced RAG system...")
        self.intent_extractor = EnhancedIntentExtractor()
        self._load_dataset(dataset_path)
        
        if len(self.knowledge_df) > 0:
            self._create_vector_database()
        else:
            self.index = None
            print("⚠ Running without RAG")
    
    def _load_dataset(self, dataset_path: str):
        if not os.path.exists(dataset_path):
            print(f"⚠ Dataset {dataset_path} not found, using default")
            self.knowledge_df = pd.DataFrame(columns=['requirement', 'configuration'])
            return
        
        try:
            self.knowledge_df = pd.read_csv(dataset_path, encoding='utf-8')
            print(f"Loaded {len(self.knowledge_df)} examples from improved dataset")
            
            commands_list = []
            for _, row in self.knowledge_df.iterrows():
                config = str(row.get('configuration', ''))
                _, cmds = extract_commands_only(config)
                commands_list.append(cmds)
            
            self.knowledge_df['commands'] = commands_list
            self.knowledge_df = self.knowledge_df[self.knowledge_df['commands'].apply(len) > 0]
            print(f"Kept {len(self.knowledge_df)} valid examples with commands")
            
        except Exception as e:
            print(f"Error loading dataset: {e}")
            self.knowledge_df = pd.DataFrame(columns=['requirement', 'configuration'])
    
    def _create_vector_database(self):
        if 'requirement' in self.knowledge_df.columns:
            texts = self.knowledge_df['requirement'].fillna('').tolist()
        else:
            texts = self.knowledge_df.iloc[:, 0].fillna('').tolist()
        
        texts = [str(t) if pd.notna(t) else '' for t in texts]
        texts = [t for t in texts if t and t.lower() not in ['nan', 'null', '']]
        
        if not texts:
            print("⚠ No valid texts found for vector database")
            self.index = None
            return
        
        self.embeddings = EMBEDDING_MODEL.encode(texts, show_progress_bar=True, batch_size=32)
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(self.embeddings.astype('float32'))
        print(f"✓ Created vector database with {len(self.embeddings)} embeddings")
    
    def retrieve_guidance(self, query: str, k: int = TOP_K) -> Dict:
        if self.index is None or len(self.knowledge_df) == 0:
            return self._get_default_guidance(query)
        
        query_embedding = EMBEDDING_MODEL.encode([query])
        k_candidates = min(k * 2, len(self.knowledge_df))
        distances, indices = self.index.search(query_embedding.astype('float32'), k_candidates)
        
        candidates = []
        for idx in indices[0]:
            if idx < len(self.knowledge_df):
                row = self.knowledge_df.iloc[idx]
                metadata = {}
                if 'goal_intent' in row:
                    metadata = self.intent_extractor.extract_from_metadata(row)
                
                candidates.append({
                    'requirement': row.get('requirement', ''),
                    'commands': row.get('commands', []),
                    'metadata': metadata,
                    'distance': distances[0][list(indices[0]).index(idx)]
                })
        
        return self._aggregate_guidance(candidates[:k], query)
    
    def _aggregate_guidance(self, candidates: List[Dict], query: str) -> Dict:
        if not candidates:
            return self._get_default_guidance(query)
        
        intent_counts = Counter()
        category_counts = Counter()
        complexity_counts = Counter()
        all_required_commands = []
        all_verification_commands = []
        
        for cand in candidates:
            metadata = cand.get('metadata', {})
            if metadata:
                intent_counts[metadata.get('intent', 'general')] += 1
                category_counts[metadata.get('category', 'general')] += 1
                complexity_counts[metadata.get('complexity', 'unknown')] += 1
                all_required_commands.extend(metadata.get('required_commands', []))
                all_verification_commands.extend(metadata.get('verification_commands', []))
        
        primary_intent = intent_counts.most_common(1)[0][0] if intent_counts else 'general'
        primary_category = category_counts.most_common(1)[0][0] if category_counts else 'general'
        primary_complexity = complexity_counts.most_common(1)[0][0] if complexity_counts else 'medium'
        
        command_patterns = []
        for cand in candidates[:3]:
            for cmd in cand.get('commands', [])[:5]:
                if cmd and cmd not in command_patterns:
                    command_patterns.append(cmd)
        
        device_type = self._detect_device_type(query)
        template_commands = EnhancedIntentExtractor.get_command_template(primary_intent, device_type)
        required_commands = list(set(all_required_commands[:5] + template_commands[:3]))
        
        return {
            'required_commands': required_commands,
            'pattern_examples': '\n'.join(command_patterns[:5]),
            'intent_type': primary_intent,
            'category': primary_category,
            'complexity': primary_complexity,
            'verification_commands': list(set(all_verification_commands[:3])),
            'device_type': device_type
        }
    
    def _get_default_guidance(self, query: str) -> Dict:
        intent = self._detect_intent_from_query(query)
        device_type = self._detect_device_type(query)
        template_commands = EnhancedIntentExtractor.get_command_template(intent, device_type)
        
        return {
            'required_commands': template_commands,
            'pattern_examples': '',
            'intent_type': intent,
            'category': 'general',
            'complexity': 'medium',
            'verification_commands': [],
            'device_type': device_type
        }
    
    def _detect_intent_from_query(self, query: str) -> str:
        query_lower = query.lower()
        intent_keywords = {
            'static_route': ['static route', 'ip route', 'default gateway'],
            'ospf': ['ospf', 'open shortest path first'],
            'bgp': ['bgp', 'border gateway protocol'],
            'vlan': ['vlan', 'virtual lan'],
            'acl': ['access-list', 'acl', 'permit', 'deny'],
            'nat': ['nat', 'network address translation']
        }
        
        for intent, keywords in intent_keywords.items():
            if any(kw in query_lower for kw in keywords):
                return intent
        return 'general_config'
    
    def _detect_device_type(self, query: str) -> str:
        query_lower = query.lower()
        if any(x in query_lower for x in ['switch', 'vlan', 'trunk']):
            return 'switch'
        elif any(x in query_lower for x in ['firewall', 'asa', 'security']):
            return 'firewall'
        else:
            return 'router'