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
from typing import List, Dict, Optional, Set, Tuple
from collections import Counter
warnings.filterwarnings('ignore')

# ==================== CONFIG ====================
REQUIREMENTS_DIR = "requirements"
RESULTS_FILE = "rag_enhanced_results_top_10.csv"
RAG_DATASET = "generated_data.csv"
TOP_K = 10  # Changed from 5 to 10
MODEL_NAME = "zephyr-finetuned:latest"
CHECKPOINT_FILE = "last_processed_top_10.txt"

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
    
    # Fix wrong order: tcp eq 80 any any -> tcp any any eq 80
    if 'eq' in parts:
        eq_index = parts.index('eq')
        if eq_index < 2:  # eq is too early
            port = parts[eq_index + 1] if eq_index + 1 < len(parts) else '80'
            return f"access-list {acl_num} {action} {protocol} any any eq {port}"
    
    # Add missing any any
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
    """Remove unwanted commands like 'end', 'ip cef', etc."""
    unwanted = [
        'end', 'exit', 'quit', 'enable', 'configure', 'config',
        'ip cef', 'cef', 'service-policy', 'class-map',
        'policy-map', 'bandwidth', 'priority', 'router rip',
        'line vty', 'transport input', 'login', 'password',
        'ip domain-name', 'crypto key', 'ip ssh'
    ]
    
    filtered = []
    for cmd in commands:
        cmd_lower = cmd.lower().strip()
        # Skip if command exactly matches unwanted
        if cmd_lower in unwanted:
            continue
        # Skip if command starts with any unwanted pattern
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
        return "Router1", []
    
    device = "Router1"
    commands = []
    
    for line in text.split('\n'):
        line = line.strip()
        
        if not line:
            continue
        
        # Skip ~~~ delimiters
        if line.startswith('~~~'):
            continue
        
        # Detect device name
        if re.match(r'^[A-Za-z][A-Za-z0-9_-]{1,20}$', line):
            if not any(line.lower().startswith(kw) for kw in ['access', 'interface', 'ip', 'router', 'vlan']):
                device = line
                continue
        
        # Reject ALL garbage patterns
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
        
        # Clean line - remove any remaining prompts
        line = re.sub(r'^[A-Za-z0-9_-]+[#>]\s*', '', line)
        line = re.sub(r'^\(config[^)]*\)\s*', '', line)
        
        # Keep only lines that start with valid Cisco commands
        valid_starts = [
            'access-list', 'ip', 'interface', 'router', 'vlan', 
            'no shutdown', 'shutdown', 'description', 'name', 
            'network', 'area', 'neighbor', 'ip route', 
            'ip default-gateway', 'ip nat', 'ip access-group'
        ]
        
        if any(line.lower().startswith(start) for start in valid_starts):
            commands.append(line)
    
    # Remove duplicates while preserving order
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
        
        # Fix 1: Convert "eq telnet" → "eq 23"
        for proto, replacement in PROTOCOL_MAP.items():
            eq_pattern = rf'eq\s+{proto}\b'
            if re.search(eq_pattern, cmd_lower):
                port = replacement.split()[-1]
                cmd = re.sub(eq_pattern, f'eq {port}', cmd, flags=re.IGNORECASE)
        
        # Fix 2: Convert "deny ftp" → "deny tcp eq 21"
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
        
        # Fix 3: Fix ACL structure
        if 'access-list' in cmd_lower:
            cmd = fix_acl_structure(cmd)
        
        normalized.append(cmd)
    
    return normalized

# ==================== ACL VALIDATION ====================

def validate_acl(commands: List[str]) -> List[str]:
    """Validate and fix ACL statements - WITHOUT breaking ICMP"""
    if not commands:
        return []
    
    fixed = []
    
    for cmd in commands:
        if not cmd:
            continue
            
        cmd_lower = cmd.lower()
        
        # Skip non-ACL commands
        if 'access-list' not in cmd_lower:
            fixed.append(cmd)
            continue
        
        # Fix missing source/destination for ACLs
        parts = cmd.split()
        if len(parts) >= 4:
            protocol_idx = 3
            if protocol_idx + 1 < len(parts):
                next_part = parts[protocol_idx + 1]
                if next_part not in ['any', 'host'] and not re.match(r'\d+\.\d+\.\d+\.\d+', next_part):
                    if 'eq' in cmd_lower:
                        cmd = re.sub(r'(eq\s+\d+)', r'any any \1', cmd)
                    else:
                        cmd += ' any any'
        
        # Only add eq for TCP/UDP that are missing it AND have protocol hints
        if ('tcp' in cmd_lower or 'udp' in cmd_lower) and 'eq' not in cmd_lower:
            for proto, replacement in PROTOCOL_MAP.items():
                if proto in cmd_lower and proto != 'ospf':
                    port = replacement.split()[-1]
                    if port.isdigit():
                        cmd += f' eq {port}'
                        break
        
        fixed.append(cmd)
    
    return fixed

# ==================== BUILD CLEAN CONFIG (WITH INDENTATION) ====================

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
                formatted.append(" " + cmd)  # Add indentation
        else:
            formatted.append(cmd)
    
    return f"{device}\n~~~\n" + "\n".join(formatted) + "\n~~~"

# ==================== COMMAND INTENT EXTRACTOR ====================

class CommandIntentExtractor:
    """Extract required commands and patterns from examples"""
    
    COMMAND_CATEGORIES = {
        'static_route': r'^ip route\s+',
        'ospf': r'^router ospf|^network\s+.*area',
        'acl': r'^access-list|^ip access-list',
        'interface_config': r'^interface\s+',
        'vlan': r'^vlan\s+\d+|^name\s+',
        'nat': r'^ip nat',
        'ssh': r'^ip ssh|^crypto key|^ip domain-name',
    }
    
    @staticmethod
    def extract_required_commands(examples: List[Dict], requirement: str) -> Dict:
        """Extract commands that are ESSENTIAL for this requirement type"""
        command_counter = Counter()
        category_counter = Counter()
        command_patterns = []
        
        req_lower = requirement.lower()
        intent_type = CommandIntentExtractor._detect_intent(req_lower)
        
        for ex in examples:
            for cmd in ex.get('commands', []):
                cmd_lower = cmd.lower()
                base_parts = cmd_lower.split()[:3]
                base_key = " ".join(base_parts) if len(base_parts) >= 2 else cmd_lower
                command_counter[base_key] += 1
                command_patterns.append(cmd_lower)
                
                for cat, pattern in CommandIntentExtractor.COMMAND_CATEGORIES.items():
                    if re.match(pattern, cmd_lower, re.IGNORECASE):
                        category_counter[cat] += 1
        
        required_commands = []
        intent_commands = CommandIntentExtractor._get_intent_commands(intent_type, req_lower)
        required_commands.extend(intent_commands)
        
        for cmd, count in command_counter.most_common(10):
            if count >= 2 and cmd not in required_commands:
                required_commands.append(cmd)
        
        dominant_categories = [cat for cat, count in category_counter.most_common(3) if count >= 2]
        pattern_examples = CommandIntentExtractor._get_category_patterns(dominant_categories, command_patterns)
        
        return {
            'required_commands': required_commands[:8],
            'pattern_examples': pattern_examples,
            'dominant_categories': dominant_categories,
            'intent_type': intent_type
        }
    
    @staticmethod
    def _detect_intent(requirement: str) -> str:
        if any(x in requirement for x in ['static route', 'static routing']):
            return 'static_route'
        elif any(x in requirement for x in ['ospf', 'dynamic routing']):
            return 'ospf'
        elif any(x in requirement for x in ['acl', 'access-list', 'permit', 'deny', 'block', 'allow']):
            return 'acl'
        elif any(x in requirement for x in ['vlan', 'switch']):
            return 'vlan'
        elif any(x in requirement for x in ['nat', 'network address translation']):
            return 'nat'
        elif any(x in requirement for x in ['ssh', 'secure shell']):
            return 'ssh'
        elif any(x in requirement for x in ['interface', 'gigabitethernet', 'fastethernet']):
            return 'interface'
        return 'general'
    
    @staticmethod
    def _get_intent_commands(intent: str, requirement: str) -> List[str]:
        commands = []
        
        if intent == 'static_route':
            ip_pattern = r'(\d+\.\d+\.\d+\.\d+)/?(\d+)?'
            ips = re.findall(ip_pattern, requirement)
            if len(ips) >= 2:
                commands.append(f"ip route {ips[0][0]} 255.255.255.0 {ips[1][0]}")
            else:
                commands.append("ip route <network> <mask> <next-hop>")
        
        elif intent == 'ospf':
            commands.append("router ospf 1")
            commands.append("network <network> <wildcard> area 0")
        
        elif intent == 'acl':
            commands.append("access-list 100 permit/deny tcp any any eq <port>")
            commands.append("interface GigabitEthernet0/0")
            commands.append("ip access-group 100 in")
            commands.append("no shutdown")
        
        elif intent == 'vlan':
            commands.append("vlan 10")
            commands.append("name VLAN_NAME")
            commands.append("interface vlan10")
            commands.append("ip address <ip> <mask>")
            commands.append("no shutdown")
        
        elif intent == 'nat':
            commands.append("ip nat inside source list <acl> interface <interface> overload")
            commands.append("ip nat inside")
            commands.append("ip nat outside")
        
        elif intent == 'ssh':
            commands.append("ip domain-name example.com")
            commands.append("crypto key generate rsa modulus 2048")
            commands.append("ip ssh version 2")
            commands.append("line vty 0 4")
            commands.append("transport input ssh")
        
        elif intent == 'interface':
            commands.append("interface GigabitEthernet0/0")
            commands.append("ip address <ip> <mask>")
            commands.append("no shutdown")
        
        return commands
    
    @staticmethod
    def _get_category_patterns(categories: List[str], command_patterns: List[str]) -> str:
        patterns = []
        for cat in categories[:3]:
            if cat == 'static_route' and command_patterns:
                for cmd in command_patterns:
                    if 'ip route' in cmd and '255' in cmd:
                        patterns.append(f"Static route: {cmd}")
                        break
            elif cat == 'ospf' and command_patterns:
                for cmd in command_patterns:
                    if 'router ospf' in cmd or 'network' in cmd:
                        patterns.append(f"OSPF: {cmd}")
                        break
            elif cat == 'acl' and command_patterns:
                for cmd in command_patterns:
                    if 'access-list' in cmd and ('permit' in cmd or 'deny' in cmd):
                        patterns.append(f"ACL: {cmd}")
                        break
        return "\n".join(patterns) if patterns else ""

# ==================== RAG SYSTEM ====================

class RAGConstraintSystem:
    """RAG system with constraint extraction"""
    
    def __init__(self, dataset_path: str):
        print("Initializing RAG constraint system...")
        self.formatter = ConfigFormatter()
        self.intent_extractor = CommandIntentExtractor()
        self._load_dataset(dataset_path)
        
        if len(self.knowledge_df) > 0:
            self._create_vector_database()
        else:
            self.index = None
            print("⚠ Running without RAG")
    
    def _load_dataset(self, dataset_path: str):
        if not os.path.exists(dataset_path):
            self.knowledge_df = pd.DataFrame(columns=['requirement', 'configuration'])
            return
        
        try:
            for encoding in ['utf-8', 'latin-1']:
                try:
                    self.knowledge_df = pd.read_csv(dataset_path, encoding=encoding)
                    break
                except:
                    continue
            
            self.knowledge_df.columns = self.knowledge_df.columns.str.strip()
            print(f"Loaded {len(self.knowledge_df)} examples")
            
            commands_list = []
            for _, row in self.knowledge_df.iterrows():
                config = str(row.get('configuration', ''))
                _, cmds = extract_commands_only(config)
                commands_list.append(cmds)
            
            self.knowledge_df['commands'] = commands_list
            self.knowledge_df = self.knowledge_df[self.knowledge_df['commands'].apply(len) > 0]
            print(f"Kept {len(self.knowledge_df)} valid examples")
            
        except Exception as e:
            print(f"Error loading dataset: {e}")
            self.knowledge_df = pd.DataFrame(columns=['requirement', 'configuration'])
    
    def _create_vector_database(self):
        self.knowledge_df['requirement'] = self.knowledge_df['requirement'].fillna('')
        texts = self.knowledge_df['requirement'].tolist()
        self.embeddings = EMBEDDING_MODEL.encode(texts, show_progress_bar=True, batch_size=32)
        
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(self.embeddings.astype('float32'))
        print(f"✓ Created vector database with {len(self.embeddings)} embeddings")
    
    def retrieve_guidance(self, query: str, k: int = TOP_K) -> Dict:
        if self.index is None or len(self.knowledge_df) == 0:
            intent = CommandIntentExtractor._detect_intent(query.lower())
            return {
                'required_commands': CommandIntentExtractor._get_intent_commands(intent, query),
                'pattern_examples': "",
                'intent_type': intent
            }
        
        query_embedding = EMBEDDING_MODEL.encode([query])
        k_candidates = min(k * 2, len(self.knowledge_df))
        distances, indices = self.index.search(query_embedding.astype('float32'), k_candidates)
        
        candidates = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.knowledge_df):
                row = self.knowledge_df.iloc[idx]
                candidates.append({
                    'requirement': row.get('requirement', ''),
                    'commands': row.get('commands', []),
                })
        
        intent_guidance = self.intent_extractor.extract_required_commands(candidates[:k], query)
        return intent_guidance

# ==================== CONFIG FORMATTER ====================

class ConfigFormatter:
    def extract_device_and_commands(self, config_text: str) -> Tuple[str, List[str]]:
        if pd.isna(config_text) or not config_text:
            return "Router", []
        
        config_str = str(config_text)
        pattern = r'([A-Za-z0-9_-]+)\s*\n~~~\s*\n(.*?)\n~~~'
        match = re.search(pattern, config_str, re.DOTALL)
        if match:
            device = match.group(1).strip()
            commands = [cmd.strip() for cmd in match.group(2).strip().split('\n') if cmd.strip()]
            return device, commands
        
        lines = config_str.strip().split('\n')
        commands = [line.strip() for line in lines if line.strip() and not line.strip().startswith('!')]
        return "Router", commands
    
    def clean_config_text(self, config_text: str) -> str:
        if pd.isna(config_text):
            return ""
        
        config_str = str(config_text)
        config_str = re.sub(r'```[\w]*\n', '', config_str)
        config_str = re.sub(r'\n```', '\n', config_str)
        
        lines = config_str.split('\n')
        clean_lines = []
        skip_patterns = [r'^Note:', r'^Example', r'^Goal:', r'^Steps:', r'^---', r'^===', r'^```']
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            skip = any(re.match(pattern, line, re.IGNORECASE) for pattern in skip_patterns)
            if not skip and len(line) > 2:
                clean_lines.append(line)
        
        return '\n'.join(clean_lines)
    
    def format_config(self, device: str, commands: List[str]) -> str:
        clean_commands = []
        seen = set()
        
        for cmd in commands:
            cmd = cmd.strip()
            if cmd and cmd not in seen and not cmd.startswith('!') and not cmd.startswith('#'):
                seen.add(cmd)
                clean_commands.append(cmd)
        
        if not clean_commands:
            clean_commands = ["! Configuration generated"]
        
        formatted = f"{device}\n~~~\n"
        formatted += "\n".join(clean_commands)
        formatted += "\n~~~"
        return formatted

# ==================== PROMPTS ====================

def get_execution_prompt(requirement: str, guidance: Dict) -> str:
    required_text = ""
    if guidance['required_commands']:
        required_text = "MANDATORY COMMANDS (MUST BE INCLUDED):\n"
        for cmd in guidance['required_commands']:
            required_text += f"  • {cmd}\n"
    
    pattern_text = ""
    if guidance.get('pattern_examples'):
        pattern_text = f"\nREFERENCE PATTERNS:\n{guidance['pattern_examples']}\n"
    
    return f"""You are a senior Cisco IOS engineer.

REQUIREMENT:
{requirement}

{required_text}

{pattern_text}

STRICT RULES:
1. Include EVERY command from the MANDATORY list
2. NO router prompts (Router#, Router(config)#)
3. NO explanations or comments
4. Use EXACT format:

DeviceName
~~~
<commands>
~~~

Generate the complete configuration now:"""

# ==================== PROCESSING ====================

def call_zephyr_model(prompt: str, temperature: float = 0.1) -> str:
    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[{'role': 'user', 'content': prompt}],
            options={'temperature': temperature, 'top_p': 0.9, 'num_predict': 1024, 'repeat_penalty': 1.1}
        )
        return response['message']['content'].strip()
    except Exception as e:
        print(f"   ⚠ Model call failed: {e}")
        return f"Error: {str(e)}"

def process_requirement(requirement: str, rag_system: RAGConstraintSystem, 
                       formatter: ConfigFormatter) -> Dict:
    results = {
        'Requirement': requirement,
        'Intent Type': '',
        'Required Commands': '',
        'Generated Configuration': '',
        'Valid': False,
        'Issues': '',
        'Total Time': 0
    }
    
    total_start = time.time()
    
    print(f"\n{'='*80}")
    print(f"Processing: {requirement[:80]}...")
    print('='*80)
    
    # Step 1: Get guidance
    print("1. Extracting guidance...")
    start = time.time()
    guidance = rag_system.retrieve_guidance(requirement)
    print(f"   ✓ Intent: {guidance['intent_type']}")
    print(f"   ✓ Required: {len(guidance['required_commands'])} commands")
    
    results['Intent Type'] = guidance['intent_type']
    results['Required Commands'] = "; ".join(guidance['required_commands'][:3])
    
    # Step 2: Generate
    print("\n2. Generating configuration...")
    start = time.time()
    prompt = get_execution_prompt(requirement, guidance)
    raw_config = call_zephyr_model(prompt, temperature=0.1)
    
    # Step 3: Extract and clean
    device, commands = extract_commands_only(raw_config)
    
    # Apply all normalizations
    commands = normalize_protocols(commands)
    commands = validate_acl(commands)
    commands = filter_unwanted_commands(commands)
    
    # Final cleanup - remove any leftover eq + protocol
    commands = [
        c for c in commands
        if not re.search(r'\b(eq\s+[a-zA-Z]+)', c)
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
    
    # Validate
    has_garbage = False
    has_prompts = False
    
    if final_config:
        config_lower = final_config.lower()
        has_garbage = any(x in config_lower for x in ['#', '>', '(config', 'quality of service', 'ip cef', 'end', 'exit'])
        has_prompts = bool(re.search(r'[A-Za-z0-9_-]+[#>]', final_config))
    
    results['Valid'] = not (has_garbage or has_prompts)
    results['Issues'] = []
    if has_garbage:
        results['Issues'] = "Garbage output detected"
    elif has_prompts:
        results['Issues'] = "Router prompts detected"
    else:
        results['Issues'] = "None"
    
    results['Total Time'] = time.time() - total_start
    
    print(f"\n   ✓ Final commands: {len(unique)}")
    print(f"   ✓ Valid: {results['Valid']}")
    print(f"   ✓ Issues: {results['Issues']}")
    
    print("\n   Configuration Preview:")
    for line in final_config.split('\n')[:6]:
        print(f"     {line}")
    
    return results

# ==================== HELPER FUNCTIONS ====================

def combine_datasets(directory: str) -> pd.DataFrame:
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
    file_exists = os.path.isfile(filename)
    df = pd.DataFrame([row_data])
    df.to_csv(filename, mode='a', header=not file_exists, index=False)

def get_last_processed() -> int:
    try:
        with open(CHECKPOINT_FILE, 'r') as f:
            return int(f.read().strip())
    except:
        return 0

def save_checkpoint(row: int) -> None:
    with open(CHECKPOINT_FILE, 'w') as f:
        f.write(str(row))

# ==================== MAIN ====================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("FINAL CISCO CONFIGURATION GENERATOR")
    print("Complete Protocol Normalization | Strict Format | No Garbage")
    print("="*80)
    
    # Initialize
    print("\nInitializing system...")
    rag_system = RAGConstraintSystem(RAG_DATASET)
    formatter = ConfigFormatter()
    
    # Load requirements
    print(f"\nLoading requirements from '{REQUIREMENTS_DIR}'...")
    if not os.path.exists(REQUIREMENTS_DIR):
        print(f"❌ Directory '{REQUIREMENTS_DIR}' not found!")
        sys.exit(1)
    
    requirements_df = combine_datasets(REQUIREMENTS_DIR)
    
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
    print(f"✓ Loaded {total_requirements} requirements")
    
    # Process ALL requirements
    start_row = get_last_processed()
    print(f"\nStarting from row {start_row + 1}")
    print(f"Total to process: {total_requirements - start_row}")
    
    processed_count = 0
    for idx in range(start_row, total_requirements):
        req = str(requirements_df.iloc[idx][req_col]).strip()
        if not req or req.lower() in ['nan', 'null', '']:
            save_checkpoint(idx)
            continue
        
        processed_count += 1
        print(f"\n\n[{idx + 1}/{total_requirements}] - Processing #{processed_count}")
        
        try:
            results = process_requirement(req, rag_system, formatter)
            append_to_csv(RESULTS_FILE, results)
            save_checkpoint(idx)
            time.sleep(0.5)
        except KeyboardInterrupt:
            print("\n\n⚠ Interrupted by user. Saving checkpoint...")
            save_checkpoint(idx)
            print(f"Processed {processed_count} out of {total_requirements - start_row} requirements")
            sys.exit(0)
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
            save_checkpoint(idx)
    
    print("\n" + "="*80)
    print("COMPLETE!")
    print(f"Results saved to: {RESULTS_FILE}")
    print(f"Processed {processed_count} requirements")
    print(f"Total in dataset: {total_requirements}")
    print("="*80)