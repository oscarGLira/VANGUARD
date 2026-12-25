import os
import sys
import time
import glob
import pandas as pd
import ollama
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import warnings
import re
import json
from typing import List, Dict, Optional, Set, Tuple
from collections import Counter
from datetime import datetime
warnings.filterwarnings('ignore')

# ==================== CONFIG ====================
REQUIREMENTS_DIR = "requirements"
RESULTS_FILE = "rag_enhanced_results_V6.csv"
RAG_DATASET = "generated_data_improved2.csv"
TOP_K = 5
MODEL_NAME = "zephyr-finetuned:latest"
CHECKPOINT_FILE = "last_processed_V6.txt"

# Initialize embedding model
EMBEDDING_MODEL = SentenceTransformer('all-MiniLM-L6-v2')

# ==================== COMPLETE PROTOCOL MAP ====================

PROTOCOL_MAP = {
    "http": "tcp eq 80",
    "https": "tcp eq 443",
    "ssh": "tcp eq 22",
    "telnet": "tcp eq 23",
    "ftp": "tcp eq 21",
    "tftp": "udp eq 69",
    "smtp": "tcp eq 25",
    "pop3": "tcp eq 110",
    "imap": "tcp eq 143",
    "dns": "udp eq 53",
    "dhcp": "udp eq 67",
    "ntp": "udp eq 123",
    "snmp": "udp eq 161",
    "syslog": "udp eq 514",
    "bgp": "tcp eq 179",
    "rip": "udp eq 520",
    "ospf": "ospf",
    "ipsec": "esp",
    "gre": "gre",
    "netbios": "tcp eq 139",
    "samba": "tcp eq 445",
    "ldap": "tcp eq 389"
}

# ==================== CISCO SYNTAX NORMALIZER ====================

class CiscoSyntaxNormalizer:
    """Normalize Cisco IOS commands to correct syntax"""
    
    @staticmethod
    def normalize_acl_command(command: str) -> str:
        """Convert common mistakes to proper Cisco ACL syntax"""
        cmd = command.lower().strip()
        
        if 'access-list' not in cmd and 'ip access-list' not in cmd:
            return command
        
        # Protocol mappings (invalid -> valid)
        protocol_map = {
            'ftp': 'tcp eq 21',
            'ssh': 'tcp eq 22',
            'telnet': 'tcp eq 23',
            'smtp': 'tcp eq 25',
            'dns': 'udp eq 53',
            'http': 'tcp eq 80',
            'pop3': 'tcp eq 110',
            'ntp': 'udp eq 123',
            'imap': 'tcp eq 143',
            'snmp': 'udp eq 161',
            'https': 'tcp eq 443',
            'syslog': 'udp eq 514',
            'bgp': 'tcp eq 179',
            'rip': 'udp eq 520'
        }
        
        for invalid, valid in protocol_map.items():
            if invalid in cmd and 'eq' not in cmd:
                pattern = rf'(permit|deny)\s+{invalid}\b'
                replacement = rf'\1 {valid}'
                cmd = re.sub(pattern, replacement, cmd)
        
        return cmd
    
    @staticmethod
    def normalize_interface_command(command: str) -> str:
        """Normalize interface commands"""
        cmd = command.strip()
        
        interface_map = {
            'fa': 'FastEthernet',
            'gi': 'GigabitEthernet',
            'te': 'TenGigabitEthernet',
            'se': 'Serial',
            'vl': 'Vlan',
            'po': 'Port-channel'
        }
        
        for abbr, full in interface_map.items():
            pattern = rf'\b{abbr}(\d+)'
            cmd = re.sub(pattern, rf'{full}\1', cmd)
        
        return cmd
    
    @staticmethod
    def is_valid_command(command: str) -> bool:
        """Check if command appears to be valid Cisco IOS"""
        cmd = command.lower().strip()
        
        invalid_patterns = [
            r'^note:', r'^example', r'^output:', r'^replace',
            r'^this configuration', r'^in this example', r'^the exact',
            r'^verify', r'^steps?', r'^goal:', r'^```', r'^~~~', r'^#', r'^//'
        ]
        
        for pattern in invalid_patterns:
            if re.match(pattern, cmd):
                return False
        
        valid_keywords = [
            'access-list', 'ip', 'interface', 'router', 'vlan',
            'snmp-server', 'ntp', 'dhcp', 'crypto', 'zone-pair',
            'policy-map', 'class-map', 'service-policy', 'route'
        ]
        
        return any(keyword in cmd for keyword in valid_keywords)

# ==================== ENHANCED INTENT EXTRACTOR ====================

class EnhancedIntentExtractor:
    """Extract intent using improved dataset metadata"""
    
    @staticmethod
    def _safe_str(value) -> str:
        """Safely convert value to string, handling NaN and None"""
        if pd.isna(value) or value is None:
            return ''
        return str(value)
    
    @staticmethod
    def _safe_split(value, delimiter='; ') -> List[str]:
        """Safely split a value that might be NaN or None"""
        if pd.isna(value) or value is None:
            return []
        str_value = str(value)
        if not str_value or str_value.lower() in ['nan', 'null', '']:
            return []
        return str_value.split(delimiter)
    
    @staticmethod
    def extract_from_metadata(row: pd.Series) -> Dict:
        """Extract intent guidance from enhanced dataset metadata"""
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
        """Get command template based on intent and device type"""
        
        templates = {
            'static_route': {
                'router': ['ip route <network> <mask> <next-hop>', 'no shutdown'],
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
            'dhcp_snooping': {
                'switch': ['ip dhcp snooping', 'interface <interface>', ' ip dhcp snooping trust']
            },
            'port_security': {
                'switch': ['interface <interface>', ' switchport port-security', ' switchport port-security maximum <max>']
            },
            'qos': {
                'router': ['class-map match-any <name>', 'policy-map <name>', ' service-policy <name>']
            },
            'general_config': {
                'router': ['interface <interface>', ' ip address <ip> <mask>', ' no shutdown']
            }
        }
        
        device_templates = templates.get(intent, templates.get('general_config', {}))
        return device_templates.get(device_type, device_templates.get('router', ['! No template available']))

# ==================== ACL STRUCTURE FIX ====================

def fix_acl_structure(cmd: str) -> str:
    """Ensure ACL syntax is correct: protocol after action, eq at end"""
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

# ==================== COMMAND FILTER ====================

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

# ==================== HARD EXTRACTION ====================

def extract_commands_only(text: str) -> Tuple[str, List[str]]:
    """Extract ONLY device name and commands - NO garbage"""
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

# ==================== PROTOCOL NORMALIZATION ====================

def normalize_protocols(commands: List[str]) -> List[str]:
    """Fully normalize all protocol references"""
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
                cmd = re.sub(
                    proto_pattern,
                    rf'\1 {replacement}',
                    cmd,
                    flags=re.IGNORECASE
                )
                break
        
        if 'access-list' in cmd_lower:
            cmd = fix_acl_structure(cmd)
        
        normalized.append(cmd)
    
    return normalized

# ==================== BUILD CLEAN CONFIG ====================

def build_clean_config(device: str, commands: List[str]) -> str:
    """Authoritative rebuild with proper interface indentation"""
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

# ==================== ENHANCED RAG SYSTEM ====================

class EnhancedRAGSystem:
    """RAG system using improved dataset with metadata"""
    
    def __init__(self, dataset_path: str):
        print("Initializing Enhanced RAG system...")
        self.intent_extractor = EnhancedIntentExtractor()
        self.normalizer = CiscoSyntaxNormalizer()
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
            
            metadata_columns = ['goal_intent', 'goal_category', 'goal_complexity', 'parameters', 'required_commands']
            found_metadata = [col for col in metadata_columns if col in self.knowledge_df.columns]
            print(f"Found metadata columns: {found_metadata}")
            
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
        """Create FAISS index from requirements"""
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
        """Retrieve guidance using improved dataset"""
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
        """Aggregate guidance from multiple candidates"""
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
        """Get default guidance when no RAG available"""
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
        """Detect intent from query text"""
        query_lower = query.lower()
        
        intent_keywords = {
            'static_route': ['static route', 'ip route', 'default gateway'],
            'ospf': ['ospf', 'open shortest path first'],
            'bgp': ['bgp', 'border gateway protocol'],
            'vlan': ['vlan', 'virtual lan'],
            'acl': ['access-list', 'acl', 'permit', 'deny'],
            'nat': ['nat', 'network address translation'],
            'dhcp_snooping': ['dhcp snooping'],
            'port_security': ['port security'],
            'qos': ['qos', 'quality of service', 'traffic shaping']
        }
        
        for intent, keywords in intent_keywords.items():
            if any(kw in query_lower for kw in keywords):
                return intent
        
        return 'general_config'
    
    def _detect_device_type(self, query: str) -> str:
        """Detect device type from query"""
        query_lower = query.lower()
        
        if any(x in query_lower for x in ['switch', 'vlan', 'trunk', 'port security']):
            return 'switch'
        elif any(x in query_lower for x in ['firewall', 'asa', 'security']):
            return 'firewall'
        else:
            return 'router'

# ==================== PROMPTS ====================

def get_classifier_prompt() -> str:
    return """You are a network administrator. Classify the network requirement into one of these categories:
    - CP: Configuration Properties (interface settings, IP addressing, basic config)
    - RP: Routing Protocol (OSPF, BGP, EIGRP, static routing)
    - ACL: Access Control List (security policies, filtering)
    - TN: Tunnels (VPN, GRE, IPsec)
    
    Return only the acronym (CP, RP, ACL, or TN)."""

def get_goal_decomposition_prompt(requirement: str) -> str:
    return f"""As a network administrator, analyze this requirement and break it down into specific configuration steps.

Requirement: {requirement}

Provide output in this exact format:
Goal: [clear, concise goal statement]
Steps:
1. [Step 1]
2. [Step 2]
3. [Step 3]
...

Include only essential steps needed to implement the requirement."""

def get_enhanced_prompt(requirement: str, guidance: Dict, steps: str = "") -> str:
    """Generate enhanced prompt using guidance from improved dataset"""
    
    required_text = ""
    if guidance.get('required_commands'):
        required_text = "MANDATORY COMMANDS (MUST BE INCLUDED):\n"
        for cmd in guidance['required_commands']:
            required_text += f"  • {cmd}\n"
    
    pattern_text = ""
    if guidance.get('pattern_examples'):
        pattern_text = f"\nREFERENCE PATTERNS FROM WORKING CONFIGS:\n{guidance['pattern_examples']}\n"
    
    intent_text = f"\nINTENT: {guidance.get('intent_type', 'general')}"
    device_text = f"\nDEVICE TYPE: {guidance.get('device_type', 'router')}"
    complexity_text = f"\nCOMPLEXITY: {guidance.get('complexity', 'medium')}"
    
    verification_text = ""
    if guidance.get('verification_commands'):
        verification_text = f"\nVERIFICATION COMMANDS (for testing):\n  • " + "\n  • ".join(guidance['verification_commands'])
    
    steps_text = f"\nCONFIGURATION STEPS:\n{steps}" if steps else ""
    
    return f"""You are a senior Cisco IOS engineer generating CONFIGURATION ONLY.

REQUIREMENT: {requirement}
{intent_text}{device_text}{complexity_text}
{steps_text}

{required_text}
{pattern_text}
{verification_text}

STRICT RULES:
1. Include ALL mandatory commands
2. NO router prompts (Router#, Router(config)#)
3. NO explanations or comments
4. NO 'end', 'exit', 'enable' at the end
5. Add 'no shutdown' to all interfaces
6. Use EXACT format:

DeviceName
~~~
command1
command2
command3
~~~

Generate the complete configuration now:"""

# ==================== PROCESSING ====================

def call_model(prompt: str, temperature: float = 0.1, system_prompt: Optional[str] = None) -> str:
    """Call Ollama model"""
    try:
        messages = []
        if system_prompt:
            messages.append({'role': 'system', 'content': system_prompt})
        messages.append({'role': 'user', 'content': prompt})
        
        response = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            options={'temperature': temperature, 'top_p': 0.9, 'num_predict': 2048, 'repeat_penalty': 1.1}
        )
        return response['message']['content'].strip()
    except Exception as e:
        print(f"   ⚠ Model call failed: {e}")
        return f"Error: {str(e)}"

def process_requirement(requirement: str, rag_system: EnhancedRAGSystem) -> Dict:
    """Process a single requirement using enhanced RAG with full timing"""
    results = {
        'Requirement': requirement,
        'Requirement Type': '',
        'Type Time': 0,
        'Requirement Steps': '',
        'Steps Time': 0,
        'Intent Type': '',
        'Category': '',
        'Complexity': '',
        'Device Type': '',
        'Required Commands': '',
        'RAG Retrieval Time': 0,
        'Generated Configuration': '',
        'Configuration Time': 0,
        'Valid': False,
        'Issues': '',
        'Total Time': 0,
        'Timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    total_start = time.time()
    
    print(f"\n{'='*80}")
    print(f"Processing: {requirement[:80]}...")
    print('='*80)
    
    # Step 1: Classify requirement
    print("\n1. Classifying requirement type...")
    start_time = time.time()
    requirement_type = call_model(
        f"Classify this network requirement: {requirement}",
        system_prompt=get_classifier_prompt()
    )
    results['Requirement Type'] = requirement_type
    results['Type Time'] = round(time.time() - start_time, 2)
    print(f"   ✓ Type: {requirement_type} ({results['Type Time']}s)")
    
    # Step 2: Decompose into steps
    print("\n2. Decomposing requirement into steps...")
    start_time = time.time()
    steps = call_model(
        requirement,
        system_prompt=get_goal_decomposition_prompt(requirement)
    )
    results['Requirement Steps'] = steps
    results['Steps Time'] = round(time.time() - start_time, 2)
    print(f"   ✓ Steps generated ({results['Steps Time']}s)")
    
    # Step 3: Get enhanced guidance from RAG
    print("\n3. Extracting enhanced guidance from RAG...")
    start_time = time.time()
    guidance = rag_system.retrieve_guidance(requirement)
    results['RAG Retrieval Time'] = round(time.time() - start_time, 2)
    print(f"   ✓ Intent: {guidance['intent_type']}")
    print(f"   ✓ Category: {guidance.get('category', 'general')}")
    print(f"   ✓ Device: {guidance.get('device_type', 'router')}")
    print(f"   ✓ Required: {len(guidance['required_commands'])} commands")
    print(f"   ✓ RAG time: {results['RAG Retrieval Time']}s")
    
    results['Intent Type'] = guidance['intent_type']
    results['Category'] = guidance.get('category', 'general')
    results['Complexity'] = guidance.get('complexity', 'medium')
    results['Device Type'] = guidance.get('device_type', 'router')
    results['Required Commands'] = "; ".join(guidance['required_commands'][:5])
    
    # Step 4: Generate configuration
    print("\n4. Generating configuration...")
    start_time = time.time()
    prompt = get_enhanced_prompt(requirement, guidance, steps)
    raw_config = call_model(prompt, temperature=0.1)
    
    # Step 5: Extract and clean
    device, commands = extract_commands_only(raw_config)
    commands = normalize_protocols(commands)
    commands = filter_unwanted_commands(commands)
    
    # Remove any leftover garbage
    commands = [
        c for c in commands
        if not re.search(r'\b(eq\s+[a-zA-Z]+)', c)
        and not c.startswith('!')
        and c.strip()
    ]
    
    # Remove duplicates
    seen = set()
    unique = []
    for c in commands:
        if c and c.lower() not in seen:
            seen.add(c.lower())
            unique.append(c)
    
    # Build final config
    final_config = build_clean_config(device, unique)
    results['Generated Configuration'] = final_config
    results['Configuration Time'] = round(time.time() - start_time, 2)
    print(f"   ✓ Configuration generated ({results['Configuration Time']}s)")
    
    # Validate
    has_garbage = False
    has_prompts = False
    
    if final_config:
        config_lower = final_config.lower()
        has_garbage = any(x in config_lower for x in ['#', '>', '(config', 'quality of service', 'ip cef', 'end', 'exit', 'router static'])
        has_prompts = bool(re.search(r'[A-Za-z0-9_-]+[#>]', final_config))
    
    results['Valid'] = not (has_garbage or has_prompts)
    results['Issues'] = []
    if has_garbage:
        results['Issues'] = "Garbage output detected"
    elif has_prompts:
        results['Issues'] = "Router prompts detected"
    else:
        results['Issues'] = "None"
    
    results['Total Time'] = round(time.time() - total_start, 2)
    
    print(f"\n   ✓ Final commands: {len(unique)}")
    print(f"   ✓ Valid: {results['Valid']}")
    print(f"   ✓ Issues: {results['Issues']}")
    print(f"   ✓ Total time: {results['Total Time']}s")
    
    print("\n   Configuration Preview:")
    for line in final_config.split('\n')[:6]:
        print(f"     {line}")
    
    return results

# ==================== HELPER FUNCTIONS ====================

def combine_datasets(directory: str) -> pd.DataFrame:
    """Combine requirement files from directory"""
    combined = pd.DataFrame()
    if not os.path.exists(directory):
        return combined
    
    for file in glob.glob(os.path.join(directory, "*.csv")):
        try:
            data = pd.read_csv(file, encoding='utf-8')
            combined = pd.concat([combined, data], ignore_index=True)
            print(f"✓ Loaded {os.path.basename(file)}")
        except Exception as e:
            print(f"Error reading {file}: {e}")
    return combined

def append_to_csv(filename: str, row_data: Dict) -> None:
    """Append results to CSV"""
    file_exists = os.path.isfile(filename)
    df = pd.DataFrame([row_data])
    df.to_csv(filename, mode='a', header=not file_exists, index=False)

def get_last_processed() -> int:
    """Get last processed row from checkpoint"""
    try:
        with open(CHECKPOINT_FILE, 'r') as f:
            return int(f.read().strip())
    except:
        return 0

def save_checkpoint(row: int) -> None:
    """Save checkpoint"""
    with open(CHECKPOINT_FILE, 'w') as f:
        f.write(str(row))

# ==================== MAIN ====================

if __name__ == "__main__":
    session_start_time = time.time()
    
    print("\n" + "="*80)
    print("ENHANCED CISCO CONFIGURATION GENERATOR")
    print("With Full Timing Measurements | Improved Dataset | Higher Accuracy")
    print("="*80)
    print(f"\nSession started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Initialize enhanced RAG system with improved dataset
    print(f"\nUsing RAG dataset: {RAG_DATASET}")
    rag_init_start = time.time()
    rag_system = EnhancedRAGSystem(RAG_DATASET)
    rag_init_time = time.time() - rag_init_start
    print(f"RAG initialization time: {rag_init_time:.2f}s")
    
    # Load requirements
    print(f"\nLoading requirements from '{REQUIREMENTS_DIR}'...")
    load_start = time.time()
    if not os.path.exists(REQUIREMENTS_DIR):
        print(f"❌ Directory '{REQUIREMENTS_DIR}' not found!")
        sys.exit(1)
    
    requirements_df = combine_datasets(REQUIREMENTS_DIR)
    load_time = time.time() - load_start
    
    if requirements_df.empty:
        print("❌ No requirements found!")
        sys.exit(1)
    
    # Find requirement column
    req_col = None
    for col in requirements_df.columns:
        if 'requirement' in col.lower() or 'text' in col.lower():
            req_col = col
            break
    
    if not req_col:
        req_col = requirements_df.columns[0]
    
    total_requirements = len(requirements_df)
    print(f"✓ Loaded {total_requirements} requirements ({load_time:.2f}s)")
    
    # Process requirements
    start_row = get_last_processed()
    print(f"\nStarting from row {start_row + 1}")
    print(f"Total to process in this session: {total_requirements - start_row}")
    
    processed_count = 0
    total_processing_time = 0
    successful_valid = 0
    
    for idx in range(start_row, total_requirements):
        req = str(requirements_df.iloc[idx][req_col]).strip()
        if not req or req.lower() in ['nan', 'null', '']:
            save_checkpoint(idx)
            continue
        
        processed_count += 1
        print(f"\n\n{'='*80}")
        print(f"[{idx + 1}/{total_requirements}] - Processing requirement #{processed_count}")
        print(f"Time elapsed: {time.time() - session_start_time:.1f}s")
        print('='*80)
        
        try:
            req_start_time = time.time()
            results = process_requirement(req, rag_system)
            req_time = time.time() - req_start_time
            total_processing_time += req_time
            
            if results['Valid']:
                successful_valid += 1
            
            append_to_csv(RESULTS_FILE, results)
            save_checkpoint(idx)
            
            print(f"\n   ✓ Requirement completed in {req_time:.2f}s")
            print(f"   ✓ Average time per requirement: {total_processing_time/processed_count:.2f}s")
            
            time.sleep(0.5)
        except KeyboardInterrupt:
            print("\n\n⚠ Interrupted by user. Saving checkpoint...")
            save_checkpoint(idx)
            print(f"Processed {processed_count} out of {total_requirements - start_row} requirements")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
            save_checkpoint(idx)
    
    # Session summary
    session_total_time = time.time() - session_start_time
    
    print("\n" + "="*80)
    print("SESSION COMPLETE!")
    print("="*80)
    print(f"\n📊 SESSION STATISTICS:")
    print(f"   • Session duration: {session_total_time:.2f}s ({session_total_time/60:.1f} minutes)")
    print(f"   • Requirements processed: {processed_count}")
    print(f"   • Total processing time: {total_processing_time:.2f}s")
    
    # Fixed f-string syntax error - separated the conditional logic
    if processed_count > 0:
        avg_time = total_processing_time / processed_count
        success_rate = (successful_valid / processed_count) * 100
        print(f"   • Average time per requirement: {avg_time:.2f}s")
        print(f"   • Successful valid configs: {successful_valid}/{processed_count} ({success_rate:.1f}%)")
    else:
        print(f"   • Average time per requirement: N/A")
        print(f"   • Successful valid configs: 0/0 (N/A)")
    
    print(f"\n📁 OUTPUT FILES:")
    print(f"   • Results saved to: {RESULTS_FILE}")
    print(f"   • Checkpoint saved to: {CHECKPOINT_FILE}")
    print(f"\n📈 DATASET STATISTICS:")
    print(f"   • Total in dataset: {total_requirements}")
    remaining = total_requirements - start_row - processed_count
    print(f"   • Remaining: {remaining}")
    print("\n" + "="*80)