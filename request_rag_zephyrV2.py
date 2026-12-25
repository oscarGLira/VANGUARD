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
from typing import List, Dict, Optional
warnings.filterwarnings('ignore')

# ==================== CONFIG ====================
REQUIREMENTS_DIR = "requirements"
RESULTS_FILE = "rag_enhanced_resultsV2.csv"
RAG_DATASET = "generated_data.csv"
TOP_K = 3
MODEL_NAME = "zephyr-finetuned:latest"
CHECKPOINT_FILE = "last_processed_v2.txt"
MIN_CONFIG_LENGTH = 1  # Minimum commands for valid config

# Initialize embedding model
EMBEDDING_MODEL = SentenceTransformer('all-MiniLM-L6-v2')

class CiscoSyntaxNormalizer:
    """Normalize Cisco IOS commands to correct syntax"""
    
    @staticmethod
    def normalize_acl_command(command: str) -> str:
        """Convert common mistakes to proper Cisco ACL syntax"""
        cmd = command.lower().strip()
        
        # Skip if not an ACL command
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
            'snmptrap': 'udp eq 162',
            'ldap': 'tcp eq 389',
            'https': 'tcp eq 443',
            'syslog': 'udp eq 514',
            'smux': 'tcp eq 199',
            'irc': 'tcp eq 194',
            'bgp': 'tcp eq 179',
            'rip': 'udp eq 520'
        }
        
        # Fix invalid protocol keywords
        for invalid, valid in protocol_map.items():
            if invalid in cmd and 'eq' not in cmd:
                # Pattern: "permit/deny <protocol>" -> "permit/deny <valid>"
                pattern = rf'(permit|deny)\s+{invalid}\b'
                replacement = rf'\1 {valid}'
                cmd = re.sub(pattern, replacement, cmd)
        
        # Fix "host network" pattern (invalid)
        cmd = re.sub(r'host\s+(\d+\.\d+\.\d+)\.0', r'\1 0.0.0.255', cmd)
        
        # Fix missing port numbers
        cmd = re.sub(r'eq\s+(\w+)$', lambda m: f"eq {protocol_map.get(m.group(1), m.group(1))}", cmd)
        
        return cmd
    
    @staticmethod
    def normalize_interface_command(command: str) -> str:
        """Normalize interface commands"""
        cmd = command.strip()
        
        # Fix common interface naming
        interface_map = {
            'fa': 'FastEthernet',
            'gi': 'GigabitEthernet',
            'te': 'TenGigabitEthernet',
            'se': 'Serial',
            'vl': 'Vlan',
            'po': 'Port-channel'
        }
        
        # Expand abbreviated interface names
        for abbr, full in interface_map.items():
            pattern = rf'\b{abbr}(\d+)'
            cmd = re.sub(pattern, rf'{full}\1', cmd)
        
        return cmd
    
    @staticmethod
    def is_valid_command(command: str) -> bool:
        """Check if command appears to be valid Cisco IOS"""
        cmd = command.lower().strip()
        
        # Invalid patterns
        invalid_patterns = [
            r'^note:',
            r'^example',
            r'^output:',
            r'^replace',
            r'^this configuration',
            r'^in this example',
            r'^the exact',
            r'^verify',
            r'^steps?',
            r'^goal:',
            r'^```',
            r'^~~~',
            r'^#',
            r'^//',
            r'^\*'
        ]
        
        for pattern in invalid_patterns:
            if re.match(pattern, cmd):
                return False
        
        # Must have at least one valid Cisco command keyword
        valid_keywords = [
            'access-list', 'ip', 'interface', 'router', 'vlan',
            'snmp-server', 'ntp', 'dhcp', 'crypto', 'zone-pair',
            'policy-map', 'class-map', 'service-policy', 'route'
        ]
        
        return any(keyword in cmd for keyword in valid_keywords)

class ConfigFormatter:
    """Helper class to format configurations consistently"""
    
    def __init__(self):
        self.normalizer = CiscoSyntaxNormalizer()
    
    def extract_device_and_commands(self, config_text: str) -> tuple:
        """Extract device name and commands from various config formats"""
        if pd.isna(config_text) or not config_text:
            return "Router", []
        
        config_str = str(config_text)
        
        # Pattern 1: DeviceName\n~~~\ncommands\n~~~ (ideal format)
        pattern1 = r'([A-Za-z0-9_-]+)\s*\n~~~\s*\n(.*?)\n~~~'
        match = re.search(pattern1, config_str, re.DOTALL)
        if match:
            device = match.group(1).strip()
            commands = [cmd.strip() for cmd in match.group(2).strip().split('\n') if cmd.strip()]
            return device, commands
        
        # Pattern 2: Device(config)# style
        lines = config_str.split('\n')
        device = "Router"
        commands = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Extract device from prompt
            prompt_match = re.match(r'([A-Za-z0-9_-]+)[\(#]', line)
            if prompt_match:
                device = prompt_match.group(1)
            
            # Clean and collect commands
            clean_line = re.sub(r'^[A-Za-z0-9_-]+[\(#][^\)]*[\)#]\s*', '', line)
            if clean_line and self.normalizer.is_valid_command(clean_line):
                commands.append(clean_line)
        
        return device, commands
    
    def clean_config_text(self, config_text: str) -> str:
        """Remove explanations, notes, and extra text from config"""
        if pd.isna(config_text):
            return ""
        
        config_str = str(config_text)
        
        # Remove markdown code blocks
        config_str = re.sub(r'```[\w]*\n', '', config_str)
        config_str = re.sub(r'\n```', '\n', config_str)
        
        # Split into lines and filter
        lines = config_str.split('\n')
        clean_lines = []
        
        for line in lines:
            line = line.strip()
            
            # Skip lines that are clearly not config commands
            skip_patterns = [
                r'^Note:',
                r'^Example',
                r'^In this example',
                r'^The exact',
                r'^This configuration',
                r'^Output',
                r'^Goal:',
                r'^Steps:',
                r'^Replace',
                r'^Do not include',
                r'^Verify',
                r'^---',
                r'^===',
                r'^```',
                r'^[0-9]+\.'  # Numbered lists
            ]
            
            skip = False
            for pattern in skip_patterns:
                if re.match(pattern, line, re.IGNORECASE):
                    skip = True
                    break
            
            if not skip and line and self.normalizer.is_valid_command(line):
                clean_lines.append(line)
        
        return '\n'.join(clean_lines)
    
    def format_config(self, device: str, commands: List[str]) -> str:
        """Format configuration in the required Device\n~~~\ncommands\n~~~ format"""
        # Normalize commands
        normalized_commands = []
        for cmd in commands:
            cmd = self.normalizer.normalize_acl_command(cmd)
            cmd = self.normalizer.normalize_interface_command(cmd)
            if self.normalizer.is_valid_command(cmd):
                normalized_commands.append(cmd)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_commands = []
        for cmd in normalized_commands:
            if cmd not in seen:
                seen.add(cmd)
                unique_commands.append(cmd)
        
        if not unique_commands:
            unique_commands = ["! No valid configuration commands generated"]
        
        formatted = f"{device}\n~~~\n"
        for cmd in unique_commands:
            formatted += f"{cmd}\n"
        formatted += "~~~"
        
        return formatted
    
    def normalize_config_for_display(self, config_text: str) -> str:
        """Normalize config for display in RAG context"""
        device, commands = self.extract_device_and_commands(config_text)
        
        # Format for display (limited commands for preview)
        display_commands = commands[:5]
        if len(commands) > 5:
            display_commands.append(f"... (and {len(commands) - 5} more commands)")
        
        formatted = f"Device: {device}\n"
        formatted += "Configuration Commands:\n"
        for cmd in display_commands:
            formatted += f"  {cmd}\n"
        
        return formatted

class IntentExtractor:
    """Extract intent keywords from requirements for better retrieval"""
    
    @staticmethod
    def extract_intent(text: str) -> str:
        """Extract key intent tokens from requirement text"""
        text = text.lower()
        keywords = []
        
        # Protocol keywords
        protocols = ['ssh', 'http', 'https', 'ftp', 'tftp', 'snmp', 'icmp', 
                    'telnet', 'dns', 'ntp', 'dhcp', 'bgp', 'ospf', 'eigrp',
                    'rip', 'vlan', 'vpn', 'ipsec', 'gre', 'nat']
        
        for proto in protocols:
            if proto in text:
                keywords.append(proto)
        
        # Action keywords
        actions = ['deny', 'permit', 'allow', 'block', 'restrict', 'enable', 'configure']
        for action in actions:
            if action in text:
                keywords.append(action)
        
        # Direction keywords
        directions = ['inbound', 'outbound', 'ingress', 'egress', 'lan', 'wan']
        for direction in directions:
            if direction in text:
                keywords.append(direction)
        
        # Device keywords
        devices = ['router', 'switch', 'firewall', 'coreswitch', 'edgeswitch']
        for device in devices:
            if device in text:
                keywords.append(device)
        
        return " ".join(keywords)

# DISABLED FALLBACK - All requirements go through LLM
class RuleBasedFallback:
    @staticmethod
    def generate_acl_fallback(requirement: str) -> Optional[str]:
        """DISABLED - Returns None for all requirements to force LLM processing"""
        return None

class RAGSystem:
    def __init__(self, dataset_path: str):
        """Initialize RAG system with vector database"""
        print("Initializing RAG system...")
        
        self.formatter = ConfigFormatter()
        self.intent_extractor = IntentExtractor()
        self.fallback = RuleBasedFallback()
        
        # Load and filter knowledge base
        self._load_and_filter_dataset(dataset_path)
        
        # Create embeddings for retrieval
        self._create_vector_database()
    
    def _load_and_filter_dataset(self, dataset_path: str):
        """Load dataset and filter out invalid examples"""
        # Load knowledge base
        self.knowledge_df = pd.read_csv(dataset_path, sep=',', encoding='utf-8', quotechar='"')
        
        # Clean column names
        self.knowledge_df.columns = self.knowledge_df.columns.str.strip()
        
        print(f"Dataset columns found: {self.knowledge_df.columns.tolist()}")
        print(f"Loaded {len(self.knowledge_df)} raw examples")
        
        # Check if required columns exist
        required_cols = ['requirement', 'goal', 'configuration']
        missing_cols = [col for col in required_cols if col not in self.knowledge_df.columns]
        
        if missing_cols:
            print(f"ERROR: Missing required columns: {missing_cols}")
            sys.exit(1)
        
        # Filter out invalid configurations
        self._filter_valid_configs()
        
        # Normalize configurations
        self._normalize_configurations()
        
        print(f"Kept {len(self.knowledge_df)} valid examples after filtering")
    
    def _filter_valid_configs(self):
        """Filter out examples with invalid configurations"""
        def is_valid_config(row):
            config = str(row['configuration']) if pd.notna(row['configuration']) else ""
            
            # Check for invalid patterns
            invalid_patterns = [
                "Note:", "Example", "This configuration", "Output:",
                "Replace", "Verify", "Steps:", "Goal:", "```",
                "In this example", "The exact"
            ]
            
            config_lower = config.lower()
            for pattern in invalid_patterns:
                if pattern.lower() in config_lower:
                    return False
            
            # Must contain at least one valid Cisco command
            valid_keywords = ['access-list', 'ip', 'interface', 'router', 'vlan']
            return any(keyword in config_lower for keyword in valid_keywords)
        
        # Apply filter
        original_len = len(self.knowledge_df)
        self.knowledge_df = self.knowledge_df[self.knowledge_df.apply(is_valid_config, axis=1)]
        
        print(f"Filtered out {original_len - len(self.knowledge_df)} invalid examples")
    
    def _normalize_configurations(self):
        """Normalize all configurations to clean format"""
        print("Normalizing configurations...")
        
        normalized_configs = []
        normalized_display = []
        
        for idx, row in self.knowledge_df.iterrows():
            config = row['configuration']
            
            # Clean the config
            clean_config = self.formatter.clean_config_text(config)
            
            # Extract device and commands
            device, commands = self.formatter.extract_device_and_commands(clean_config)
            
            # Format properly
            formatted_config = self.formatter.format_config(device, commands)
            normalized_configs.append(formatted_config)
            
            # Create display version for retrieval text
            display_config = self.formatter.normalize_config_for_display(formatted_config)
            normalized_display.append(display_config)
        
        self.knowledge_df['normalized_config'] = normalized_configs
        self.knowledge_df['display_config'] = normalized_display
        
        print(f"✓ Normalized {len(normalized_configs)} configurations")
    
    def _create_vector_database(self):
        """Create FAISS vector database for semantic search"""
        print("Creating vector database...")
        
        # Fill NaN values
        self.knowledge_df['requirement'] = self.knowledge_df['requirement'].fillna('')
        
        # Extract intent for better retrieval
        self.knowledge_df['intent'] = self.knowledge_df['requirement'].apply(
            self.intent_extractor.extract_intent
        )
        
        # Create retrieval text with intent focus (not polluted by config details)
        self.knowledge_df['retrieval_text'] = (
            "Requirement: " + self.knowledge_df['requirement'] + "\n" +
            "Intent: " + self.knowledge_df['intent']
        )
        
        # Generate embeddings
        texts = self.knowledge_df['retrieval_text'].tolist()
        print(f"Generating embeddings for {len(texts)} texts...")
        self.embeddings = EMBEDDING_MODEL.encode(texts, show_progress_bar=True, batch_size=32)
        
        # Create FAISS index
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(self.embeddings.astype('float32'))
        
        print(f"✓ Created vector database with {len(self.embeddings)} embeddings")
    
    def retrieve_similar_examples(self, query: str, k: int = TOP_K) -> List[Dict]:
        """Retrieve most similar examples using semantic search"""
        # Enhance query with intent
        query_intent = self.intent_extractor.extract_intent(query)
        enhanced_query = f"Requirement: {query}\nIntent: {query_intent}"
        
        query_embedding = EMBEDDING_MODEL.encode([enhanced_query])
        distances, indices = self.index.search(query_embedding.astype('float32'), k)
        
        retrieved_examples = []
        for idx in indices[0]:
            example = self.knowledge_df.iloc[idx]
            dist = distances[0][list(indices[0]).index(idx)]
            similarity_score = max(0, 1 - (dist / 2))
            
            # Extract device and commands from normalized config
            device, commands = self.formatter.extract_device_and_commands(example['normalized_config'])
            
            retrieved_examples.append({
                'requirement': example['requirement'],
                'goal': example['goal'] if 'goal' in example else "",
                'device': device,
                'commands': commands,
                'raw_config': example['normalized_config'],
                'similarity_score': similarity_score
            })
        
        return retrieved_examples
    
    def format_retrieved_examples(self, examples: List[Dict]) -> str:
        """Format retrieved examples for prompt context"""
        formatted = []
        for i, ex in enumerate(examples, 1):
            commands_preview = "\n".join([f"  {cmd}" for cmd in ex['commands'][:5]])
            if len(ex['commands']) > 5:
                commands_preview += f"\n  ... (and {len(ex['commands']) - 5} more commands)"
            
            formatted.append(
                f"Example {i} (Similarity: {ex['similarity_score']:.2f}):\n"
                f"Requirement: {ex['requirement']}\n"
                f"Device: {ex['device']}\n"
                f"Configuration:\n{commands_preview}"
            )
        
        return "\n\n".join(formatted)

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

def get_rag_config_prompt(requirement: str, steps: str, examples_text: str) -> str:
    return f"""
You are a Cisco IOS expert.

STRICT RULES:
- ONLY valid Cisco IOS commands
- NO explanations, notes, or comments outside the configuration block
- NO invalid syntax like 'deny ftp' (use proper 'deny tcp eq 21' instead)
- ALWAYS use correct port-based syntax (e.g., 'tcp eq 22' for SSH)
- MUST follow Cisco ACL best practices
- Each command must be on its own line

REFERENCE EXAMPLES (use as patterns only):
{examples_text}

REQUIREMENT:
{requirement}

STEPS:
{steps}

OUTPUT FORMAT - YOU MUST FOLLOW THIS EXACTLY:
DeviceName
~~~
command1
command2
command3
...
~~~

- DeviceName should be simple like "Router1", "Switch1", "Firewall"
- Put each Cisco IOS command on its own line between the ~~~ delimiters
- Do not include any text outside the ~~~ block

Generate the configuration now:
"""

# ==================== MODEL INTERACTION ====================
def call_zephyr_model(prompt: str, system_prompt: Optional[str] = None, max_retries: int = 3) -> str:
    """Call the Zephyr model with retry logic"""
    for attempt in range(max_retries):
        try:
            messages = []
            
            if system_prompt:
                messages.append({'role': 'system', 'content': system_prompt})
            
            messages.append({'role': 'user', 'content': prompt})
            
            response = ollama.chat(
                model=MODEL_NAME,
                messages=messages,
                options={
                    'temperature': 0.1,  # Lower temperature for more deterministic output
                    'top_p': 0.9,
                    'num_predict': 2048
                }
            )
            
            return response['message']['content'].strip()
            
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"Attempt {attempt + 1} failed: {e}. Retrying...")
                time.sleep(2)
            else:
                print(f"All {max_retries} attempts failed: {e}")
                return f"Error: {str(e)}"
    
    return "Error: Failed to get response"

def validate_and_fix_config_format(config_text: str, formatter: ConfigFormatter) -> str:
    """Ensure the generated config follows the required format"""
    if not config_text or config_text.startswith('Error:'):
        return "Router\n~~~\n! Failed to generate configuration\n~~~"
    
    # Clean and extract
    device, commands = formatter.extract_device_and_commands(config_text)
    
    # Filter valid commands
    valid_commands = []
    for cmd in commands:
        if formatter.normalizer.is_valid_command(cmd):
            cmd = formatter.normalizer.normalize_acl_command(cmd)
            cmd = formatter.normalizer.normalize_interface_command(cmd)
            valid_commands.append(cmd)
    
    if not valid_commands:
        valid_commands = ["! No valid configuration commands generated"]
    
    # Format properly
    return formatter.format_config(device, valid_commands)

# ==================== CHECKPOINT FUNCTIONS ====================
def get_last_processed() -> int:
    """Read last processed row number from checkpoint file"""
    try:
        with open(CHECKPOINT_FILE, 'r') as f:
            last_row = int(f.read().strip())
            print(f"✓ Found checkpoint: Last processed row = {last_row}")
            return last_row
    except FileNotFoundError:
        print("✗ No checkpoint file found. Starting from beginning.")
        return 0
    except Exception as e:
        print(f"✗ Error reading checkpoint: {e}. Starting from beginning.")
        return 0

def save_checkpoint(row_number: int) -> None:
    """Save current row number to checkpoint file"""
    try:
        with open(CHECKPOINT_FILE, 'w') as f:
            f.write(str(row_number))
        print(f"  ✓ Checkpoint saved: row {row_number + 1}")
    except Exception as e:
        print(f"✗ Error saving checkpoint: {e}")

# ==================== PROCESSING PIPELINE ====================
def process_requirement_with_rag(requirement: str, rag_system: RAGSystem, formatter: ConfigFormatter) -> Dict:
    """Process requirement using RAG-enhanced pipeline - ALL requirements go through LLM"""
    
    results = {
        'Requirement': requirement,
        'Requirement Type': '',
        'Type time': 0,
        'Requirement Steps': '',
        'Steps Time': 0,
        'Retrieved Examples Count': 0,
        'LLM Config Agent': 'Zephyr-RAG',
        'LLM Configuration Answer': '',
        'Configuration Time': 0,
        'Total Time': 0
    }
    
    total_start_time = time.time()
    
    print(f"\n{'='*80}")
    print(f"PROCESSING: {requirement[:80]}...")
    print('='*80)
    
    # FALLBACK IS DISABLED - All requirements go through full RAG pipeline
    print("\n0. Using full RAG pipeline (fallback disabled)...")
    
    # Step 1: Classify requirement
    print("\n1. Classifying requirement type...")
    start_time = time.time()
    requirement_type = call_zephyr_model(
        f"Classify this network requirement: {requirement}",
        system_prompt=get_classifier_prompt()
    )
    results['Requirement Type'] = requirement_type
    results['Type time'] = round(time.time() - start_time, 2)
    print(f"   ✓ Type: {requirement_type} ({results['Type time']}s)")
    
    # Step 2: Decompose into steps
    print("\n2. Decomposing requirement into steps...")
    start_time = time.time()
    steps = call_zephyr_model(
        requirement,
        system_prompt=get_goal_decomposition_prompt(requirement)
    )
    results['Requirement Steps'] = steps
    results['Steps Time'] = round(time.time() - start_time, 2)
    print(f"   ✓ Steps generated ({results['Steps Time']}s)")
    
    # Step 3: Retrieve similar examples (RAG)
    print("\n3. Retrieving similar configurations from knowledge base...")
    start_time = time.time()
    retrieved_examples = rag_system.retrieve_similar_examples(requirement)
    results['Retrieved Examples Count'] = len(retrieved_examples)
    retrieval_time = round(time.time() - start_time, 2)
    print(f"   ✓ Retrieved {len(retrieved_examples)} examples ({retrieval_time}s)")
    
    # Display retrieved examples
    for i, ex in enumerate(retrieved_examples, 1):
        print(f"   Example {i}: {ex['requirement'][:50]}... (similarity: {ex['similarity_score']:.3f})")
        print(f"       Device: {ex['device']}, Commands: {len(ex['commands'])}")
    
    # Step 4: Generate configuration with RAG context
    print("\n4. Generating configuration with RAG context...")
    start_time = time.time()
    
    examples_text = rag_system.format_retrieved_examples(retrieved_examples)
    config_prompt = get_rag_config_prompt(requirement, steps, examples_text)
    
    configuration = call_zephyr_model(
        config_prompt,
        system_prompt="You are a Cisco IOS expert. Generate accurate configurations following strict formatting rules."
    )
    
    # Validate and fix format
    configuration = validate_and_fix_config_format(configuration, formatter)
    
    results['LLM Configuration Answer'] = configuration
    results['Configuration Time'] = round(time.time() - start_time, 2)
    results['Total Time'] = round(time.time() - total_start_time, 2)
    
    print(f"   ✓ Configuration generated ({results['Configuration Time']}s)")
    print(f"   ✓ Total processing time: {results['Total Time']}s")
    
    # Show config preview
    print("\n   Configuration Preview:")
    config_lines = configuration.split('\n')
    for i, line in enumerate(config_lines[:7]):
        print(f"     {line}")
    if len(config_lines) > 7:
        print(f"     ... and {len(config_lines) - 7} more lines")
    
    return results

# ==================== DATASET FUNCTIONS ====================
def combine_datasets(directory: str) -> pd.DataFrame:
    """Combine all CSV files from directory"""
    combined_data = pd.DataFrame()
    csv_files = glob.glob(os.path.join(directory, "*.csv"))
    
    if not csv_files:
        print(f"No CSV files found in {directory}")
        return pd.DataFrame()
    
    for file_path in csv_files:
        try:
            # Try different separators
            for sep in [',', '\t', ';']:
                try:
                    data = pd.read_csv(file_path, sep=sep, encoding='utf-8', quotechar='"')
                    if len(data.columns) > 1:  # Good separation
                        combined_data = pd.concat([combined_data, data], ignore_index=True)
                        break
                except:
                    continue
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
    
    return combined_data

def append_to_csv(filename: str, row_data: Dict) -> None:
    """Append results to CSV"""
    file_exists = os.path.isfile(filename)
    df = pd.DataFrame([row_data])
    
    # Ensure columns in correct order
    columns_order = [
        'Requirement', 'Requirement Type', 'Type time', 
        'Requirement Steps', 'Steps Time', 'Retrieved Examples Count',
        'LLM Config Agent', 'LLM Configuration Answer', 'Configuration Time',
        'Total Time'
    ]
    
    # Reorder columns
    existing_cols = [col for col in columns_order if col in df.columns]
    df = df[existing_cols]
    
    df.to_csv(filename, sep=',', mode='a', header=not file_exists, index=False, quotechar='"')

# ==================== MAIN EXECUTION ====================
if __name__ == "__main__":
    print("\n" + "="*80)
    print("RAG-ENHANCED CISCO CONFIGURATION GENERATOR")
    print("="*80)
    
    # Initialize RAG system
    print("\nInitializing RAG system...")
    rag_system = RAGSystem(RAG_DATASET)
    formatter = ConfigFormatter()
    
    # Get last processed row from checkpoint
    start_from_row = get_last_processed()
    print(f"\nWill start processing from row: {start_from_row + 1}")
    
    # Load requirements
    print(f"\nLoading requirements from '{REQUIREMENTS_DIR}'...")
    requirements_df = combine_datasets(REQUIREMENTS_DIR)
    
    if requirements_df.empty:
        print(f"No requirements found in {REQUIREMENTS_DIR}")
        sys.exit(1)
    
    # Clean column names
    requirements_df.columns = requirements_df.columns.str.strip()
    
    # Try to find requirement column
    req_column = None
    for col in requirements_df.columns:
        if 'requirement' in col.lower() or 'text' in col.lower() or 'query' in col.lower():
            req_column = col
            break
    
    if not req_column and len(requirements_df.columns) > 0:
        req_column = requirements_df.columns[0]
        print(f"Note: Using '{req_column}' as requirement column")
    
    if not req_column:
        print("ERROR: Could not find requirement column in input data")
        sys.exit(1)
    
    total_rows = len(requirements_df)
    print(f"✓ Loaded {total_rows} total requirements")
    
    # Check if we need to skip rows
    if start_from_row >= total_rows:
        print(f"\n⚠️  Checkpoint says row {start_from_row} was processed, but only {total_rows} rows exist.")
        print("  All requirements appear to be already processed.")
        sys.exit(0)
    
    if start_from_row > 0:
        remaining = total_rows - start_from_row
        print(f"✓ Skipping {start_from_row} already processed rows")
        print(f"✓ {remaining} rows remaining to process")
    
    print("\n" + "="*80)
    print("STARTING PROCESSING PIPELINE")
    print("="*80)
    
    processed_in_this_session = 0
    
    for idx, row in requirements_df.iterrows():
        # Skip already processed rows
        if idx < start_from_row:
            continue
        
        requirement = str(row[req_column]).strip()
        if not requirement or requirement.lower() in ['nan', 'null', 'none']:
            # Still save checkpoint for empty rows
            save_checkpoint(idx)
            continue
        
        processed_in_this_session += 1
        current_row = idx + 1  # Convert to 1-based for display
        
        print(f"\n\n[Row {current_row}/{total_rows}] - Session: {processed_in_this_session} processed")
        print(f"Requirement: {requirement[:100]}...")
        
        try:
            # Process with RAG (ALL requirements go through full pipeline)
            results = process_requirement_with_rag(requirement, rag_system, formatter)
            
            # Save results to CSV
            append_to_csv(RESULTS_FILE, results)
            
            # Save checkpoint after each successful processing
            save_checkpoint(idx)
            
            # Small delay to prevent rate limiting
            time.sleep(1)
            
        except Exception as e:
            print(f"\n❌ ERROR at row {current_row}: {e}")
            # Save error result but still save checkpoint
            error_result = {
                'Requirement': requirement,
                'Requirement Type': 'ERROR',
                'Type time': 0,
                'Requirement Steps': f"Error: {str(e)}",
                'Steps Time': 0,
                'Retrieved Examples Count': 0,
                'LLM Config Agent': 'Zephyr-RAG',
                'LLM Configuration Answer': f"Error: {str(e)}",
                'Configuration Time': 0,
                'Total Time': 0
            }
            append_to_csv(RESULTS_FILE, error_result)
            save_checkpoint(idx)
    
    print("\n" + "="*80)
    print("PROCESSING COMPLETE")
    print("="*80)
    print(f"Results saved to: {RESULTS_FILE}")
    print(f"Checkpoint saved to: {CHECKPOINT_FILE}")
    print(f"Total rows in dataset: {total_rows}")
    print(f"Processed in this session: {processed_in_this_session}")
    print(f"RAG knowledge base used: {len(rag_system.knowledge_df)} examples")
    
    # Final checkpoint message
    last_row = get_last_processed()
    if last_row >= total_rows:
        print("\n✅ ALL ROWS PROCESSED!")
        print("To start over, delete or reset the checkpoint file.")
    else:
        print(f"\n⏸️  Processing paused at row {last_row + 1}")
        print("Run the script again to continue.")