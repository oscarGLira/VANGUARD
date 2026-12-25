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
warnings.filterwarnings('ignore')

# ==================== CONFIG ====================
REQUIREMENTS_DIR = "requirements"
RAG_DATASET = "generated_data_improved.csv"   # USING IMPROVED DATASET
MODEL_NAME = "zephyr-finetuned:latest"
CHECKPOINT_FILE_TEMPLATE = "last_processed_V5_reference_top_{}.txt"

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

# ==================== ENHANCED INTENT EXTRACTOR (using metadata) ====================

class EnhancedIntentExtractor:
    """Extract intent using improved dataset metadata"""
    
    @staticmethod
    def extract_from_metadata(row: pd.Series) -> Dict:
        """Extract intent guidance from enhanced dataset metadata"""
        return {
            'intent': row.get('goal_intent', 'general'),
            'category': row.get('goal_category', 'general'),
            'complexity': row.get('goal_complexity', 'unknown'),
            'confidence': row.get('goal_confidence', 0.5),
            'parameters': json.loads(row.get('parameters', '{}')) if isinstance(row.get('parameters'), str) else row.get('parameters', {}),
            'required_commands': row.get('required_commands', '').split('; ') if row.get('required_commands') else [],
            'verification_commands': row.get('verification_commands', '').split('; ') if row.get('verification_commands') else [],
            'device_type': row.get('device_type', 'router'),
            'is_valid': row.get('is_valid', False)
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
    
    def __init__(self, dataset_path: str, top_k: int = 5):
        print(f"Initializing Enhanced RAG system with top_k={top_k}...")
        self.top_k = top_k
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
            
            # Check for metadata columns
            metadata_columns = ['goal_intent', 'goal_category', 'goal_complexity', 'parameters', 'required_commands']
            found_metadata = [col for col in metadata_columns if col in self.knowledge_df.columns]
            print(f"Found metadata columns: {found_metadata}")
            
            # Extract commands from configurations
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
        # Use cleaned requirement if available, otherwise original
        if 'requirement' in self.knowledge_df.columns:
            texts = self.knowledge_df['requirement'].fillna('').tolist()
        else:
            texts = self.knowledge_df.iloc[:, 0].fillna('').tolist()
        
        self.embeddings = EMBEDDING_MODEL.encode(texts, show_progress_bar=True, batch_size=32)
        
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(self.embeddings.astype('float32'))
        print(f"✓ Created vector database with {len(self.embeddings)} embeddings")
    
    def retrieve_guidance(self, query: str) -> Dict:
        """Retrieve guidance using improved dataset - RETURNS REFERENCE EXAMPLES"""
        if self.index is None or len(self.knowledge_df) == 0:
            return self._get_default_guidance(query)
        
        query_embedding = EMBEDDING_MODEL.encode([query])
        k_candidates = min(self.top_k * 2, len(self.knowledge_df))
        distances, indices = self.index.search(query_embedding.astype('float32'), k_candidates)
        
        candidates = []
        for idx in indices[0]:
            if idx < len(self.knowledge_df):
                row = self.knowledge_df.iloc[idx]
                
                # Extract metadata if available
                metadata = {}
                if 'goal_intent' in row:
                    metadata = self.intent_extractor.extract_from_metadata(row)
                
                candidates.append({
                    'requirement': row.get('requirement', ''),
                    'commands': row.get('commands', []),
                    'configuration': row.get('configuration', ''),
                    'metadata': metadata,
                    'distance': distances[0][list(indices[0]).index(idx)]
                })
        
        # Return reference examples instead of mandatory commands
        return self._get_reference_examples(candidates[:self.top_k], query)
    
    def _get_reference_examples(self, candidates: List[Dict], query: str) -> Dict:
        """Extract reference configuration examples from similar cases"""
        if not candidates:
            return self._get_default_guidance(query)
        
        # Collect reference configurations and patterns
        reference_configs = []
        command_patterns = []
        intent_counts = Counter()
        all_configs = []
        
        for i, cand in enumerate(candidates[:min(5, len(candidates))], 1):  # Show up to 5 references
            if cand.get('configuration'):
                # Clean and format the configuration for display
                config = cand['configuration']
                # Truncate very long configs to avoid token limits
                config_lines = config.split('\n')
                if len(config_lines) > 30:
                    config = '\n'.join(config_lines[:30]) + "\n... (truncated)"
                reference_configs.append(f"Example {i} (similar requirement: {cand['requirement'][:100]}...):\n{config}")
                all_configs.append(config)
            
            # Also collect command patterns (not as mandatory, but as reference)
            for cmd in cand.get('commands', [])[:10]:
                if cmd and cmd not in command_patterns:
                    command_patterns.append(cmd)
            
            # Track intent for context
            metadata = cand.get('metadata', {})
            if metadata:
                intent_counts[metadata.get('intent', 'general')] += 1
        
        # Get most common intent for context
        primary_intent = intent_counts.most_common(1)[0][0] if intent_counts else self._detect_intent_from_query(query)
        device_type = self._detect_device_type(query)
        
        # Format reference examples section
        reference_text = "\n\n" + ("="*50) + "\n\n".join(reference_configs) if reference_configs else ""
        
        # Provide pattern hints (not mandatory)
        pattern_hints = ""
        if command_patterns:
            pattern_hints = "\nCOMMAND PATTERNS OBSERVED (for reference only):\n" + "\n".join(f"  • {cmd}" for cmd in command_patterns[:8])
        
        return {
            'reference_examples': reference_text,
            'pattern_hints': pattern_hints,
            'intent_type': primary_intent,
            'device_type': device_type,
            'similar_count': len(candidates),
            'examples_count': len(reference_configs)
        }
    
    def _get_default_guidance(self, query: str) -> Dict:
        """Get default guidance when no RAG available - NO MANDATORY COMMANDS"""
        intent = self._detect_intent_from_query(query)
        device_type = self._detect_device_type(query)
        
        return {
            'reference_examples': "",
            'pattern_hints': "",
            'intent_type': intent,
            'device_type': device_type,
            'similar_count': 0,
            'examples_count': 0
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

# ==================== NEW PROMPT WITH REFERENCE EXAMPLES ====================

def get_enhanced_prompt(requirement: str, guidance: Dict) -> str:
    """Generate enhanced prompt using REFERENCE EXAMPLES (not mandatory commands)"""
    
    # Build reference examples section
    reference_section = ""
    if guidance.get('reference_examples'):
        reference_section = f"""
REFERENCE CONFIGURATION EXAMPLES (similar configurations that work):
{guidance['reference_examples']}

IMPORTANT: These are examples from similar requirements. Use them as REFERENCE only.
- Learn from the patterns and syntax used
- Adapt the commands to fit your SPECIFIC requirement
- Do NOT copy blindly - think about what each command does
"""
    
    # Add pattern hints if available (still as reference, not mandatory)
    hints_section = ""
    if guidance.get('pattern_hints'):
        hints_section = f"""
COMMAND PATTERNS OBSERVED (for reference - adapt as needed):
{guidance['pattern_hints']}
"""
    
    intent_text = f"\nINTENT DETECTED: {guidance.get('intent_type', 'general')}"
    device_text = f"\nDEVICE TYPE: {guidance.get('device_type', 'router')}"
    rag_stats = f"\nRAG RETRIEVED: {guidance.get('similar_count', 0)} similar examples ({guidance.get('examples_count', 0)} shown)"
    
    return f"""You are a senior Cisco IOS engineer generating CONFIGURATION ONLY.

REQUIREMENT: {requirement}
{intent_text}{device_text}{rag_stats}
{reference_section}
{hints_section}

CRITICAL INSTRUCTIONS:
1. Generate the complete Cisco IOS configuration that satisfies the requirement
2. Use your knowledge from fine-tuning - you already know the correct commands
3. The reference examples above are for INSPIRATION only - learn from them but adapt
4. Think step by step: What needs to be configured? What commands are needed?
5. NO router prompts (Router#, Router(config)#)
6. NO explanations or comments in the output
7. NO 'end', 'exit', 'enable' at the end
8. Add 'no shutdown' to all interfaces
9. Use EXACT format:

DeviceName
~~~
command1
command2
command3
~~~

Generate the complete configuration now:"""

# ==================== PROCESSING ====================

def call_model(prompt: str, temperature: float = 0.1) -> str:
    """Call Ollama model"""
    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[{'role': 'user', 'content': prompt}],
            options={'temperature': temperature, 'top_p': 0.9, 'num_predict': 2048, 'repeat_penalty': 1.1}
        )
        return response['message']['content'].strip()
    except Exception as e:
        print(f"   ⚠ Model call failed: {e}")
        return f"Error: {str(e)}"

def process_requirement(requirement: str, rag_system: EnhancedRAGSystem) -> Dict:
    """Process a single requirement using enhanced RAG with reference examples"""
    results = {
        'Requirement': requirement,
        'Intent Type': '',
        'Device Type': '',
        'Similar Examples Found': 0,
        'Examples Shown': 0,
        'Generated Configuration': '',
        'Valid': False,
        'Issues': '',
        'Total Time': 0
    }
    
    total_start = time.time()
    
    print(f"\n{'='*80}")
    print(f"Processing: {requirement[:80]}...")
    print('='*80)
    
    # Step 1: Get reference examples (not mandatory commands)
    print("1. Retrieving reference examples from RAG...")
    guidance = rag_system.retrieve_guidance(requirement)
    print(f"   ✓ Intent: {guidance['intent_type']}")
    print(f"   ✓ Device: {guidance.get('device_type', 'router')}")
    print(f"   ✓ Similar examples found: {guidance.get('similar_count', 0)}")
    print(f"   ✓ Examples shown: {guidance.get('examples_count', 0)}")
    
    results['Intent Type'] = guidance['intent_type']
    results['Device Type'] = guidance.get('device_type', 'router')
    results['Similar Examples Found'] = guidance.get('similar_count', 0)
    results['Examples Shown'] = guidance.get('examples_count', 0)
    
    # Step 2: Generate configuration using reference examples
    print("\n2. Generating configuration (using reference examples as inspiration)...")
    prompt = get_enhanced_prompt(requirement, guidance)
    raw_config = call_model(prompt, temperature=0.1)
    
    # Step 3: Extract and clean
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

def get_last_processed(top_k: int) -> int:
    """Get last processed row from checkpoint"""
    checkpoint_file = CHECKPOINT_FILE_TEMPLATE.format(top_k)
    try:
        with open(checkpoint_file, 'r') as f:
            return int(f.read().strip())
    except:
        return 0

def save_checkpoint(top_k: int, row: int) -> None:
    """Save checkpoint"""
    checkpoint_file = CHECKPOINT_FILE_TEMPLATE.format(top_k)
    with open(checkpoint_file, 'w') as f:
        f.write(str(row))

def run_experiment_for_top_k(top_k: int, results_file: str):
    """Run the complete experiment for a specific top_k value"""
    
    print("\n" + "="*80)
    print(f"ENHANCED CISCO CONFIGURATION GENERATOR - TOP_K = {top_k}")
    print("Using REFERENCE EXAMPLES (not mandatory commands)")
    print("="*80)
    
    # Initialize enhanced RAG system with improved dataset and specific top_k
    print(f"\nUsing RAG dataset: {RAG_DATASET}")
    rag_system = EnhancedRAGSystem(RAG_DATASET, top_k=top_k)
    
    # Load requirements
    print(f"\nLoading requirements from '{REQUIREMENTS_DIR}'...")
    if not os.path.exists(REQUIREMENTS_DIR):
        print(f"❌ Directory '{REQUIREMENTS_DIR}' not found!")
        return
    
    requirements_df = combine_datasets(REQUIREMENTS_DIR)
    
    if requirements_df.empty:
        print("❌ No requirements found!")
        return
    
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
    
    # Process requirements
    start_row = get_last_processed(top_k)
    print(f"\nStarting from row {start_row + 1}")
    print(f"Total to process: {total_requirements - start_row}")
    
    processed_count = 0
    for idx in range(start_row, total_requirements):
        req = str(requirements_df.iloc[idx][req_col]).strip()
        if not req or req.lower() in ['nan', 'null', '']:
            save_checkpoint(top_k, idx)
            continue
        
        processed_count += 1
        print(f"\n\n[{idx + 1}/{total_requirements}] - Processing #{processed_count}")
        
        try:
            results = process_requirement(req, rag_system)
            append_to_csv(results_file, results)
            save_checkpoint(top_k, idx)
            time.sleep(0.5)
        except KeyboardInterrupt:
            print("\n\n⚠ Interrupted by user. Saving checkpoint...")
            save_checkpoint(top_k, idx)
            print(f"Processed {processed_count} out of {total_requirements - start_row} requirements")
            return
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
            save_checkpoint(top_k, idx)
    
    print("\n" + "="*80)
    print(f"COMPLETE for top_k = {top_k}!")
    print(f"Results saved to: {results_file}")
    print(f"Processed {processed_count} requirements")
    print(f"Total in dataset: {total_requirements}")
    print("="*80)

# ==================== MAIN ====================

if __name__ == "__main__":
    # Run for top_k = 5, 3, and 1 using reference examples approach
    top_k_values = [5, 3, 1]
    
    # Define corresponding output files (reference-based results)
    output_files = {
        5: "rag_enhanced_results_V5_top_5_reference.csv",
        3: "rag_enhanced_results_V5_top_3_reference.csv",
        1: "rag_enhanced_results_V5_top_1_reference.csv"
    }
    
    print("\n" + "="*80)
    print("NEW APPROACH: REFERENCE EXAMPLES (NOT MANDATORY COMMANDS)")
    print("="*80)
    print("The model will use RAG results as inspiration, not strict requirements")
    print("This preserves the fine-tuned model's knowledge and reasoning ability")
    print("\nComparing with previous approach (mandatory commands):")
    print("  - Old results: rag_enhanced_results_V5.csv (top_k=5, mandatory)")
    print("  - New results: *_reference.csv (top_k=5,3,1 using reference examples)")
    print("="*80)
    
    # Run experiment for each top_k value
    for top_k in top_k_values:
        print(f"\n{'#'*80}")
        print(f"# STARTING EXPERIMENT WITH TOP_K = {top_k}")
        print(f"# Output file: {output_files[top_k]}")
        print(f"{'#'*80}")
        
        run_experiment_for_top_k(top_k, output_files[top_k])
        
        print(f"\n{'#'*80}")
        print(f"# FINISHED EXPERIMENT WITH TOP_K = {top_k}")
        print(f"{'#'*80}\n\n")
        
        # Add a small pause between experiments
        if top_k != top_k_values[-1]:
            print("Waiting 5 seconds before next experiment...")
            time.sleep(5)
    
    print("\n" + "="*80)
    print("ALL EXPERIMENTS COMPLETE!")
    print("Results saved in:")
    for k, file in output_files.items():
        print(f"  - top_k={k}: {file}")
    print("\nFILE COMPARISON:")
    print(f"  Old mandatory approach: rag_enhanced_results_V5.csv (only top_k=5)")
    print(f"  New reference approach: *_reference.csv (top_k=5, 3, and 1)")
    print("\nKEY IMPROVEMENTS:")
    print("  ✓ Using REFERENCE EXAMPLES instead of MANDATORY COMMANDS")
    print("  ✓ Model can use its fine-tuned knowledge freely")
    print("  ✓ RAG provides context without forcing specific commands")
    print("  ✓ Better reasoning capability preserved")
    print("  ✓ Model can adapt examples to specific requirements")
    print("="*80)