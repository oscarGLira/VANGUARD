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
RESULTS_FILE = "rag_enhanced_resultsV3.csv"
RAG_DATASET = "generated_data.csv"
TOP_K = 5  # Retrieve more examples for better command extraction
MODEL_NAME = "zephyr-finetuned:latest"
CHECKPOINT_FILE = "last_processed_v3.txt"

# Initialize embedding model
EMBEDDING_MODEL = SentenceTransformer('all-MiniLM-L6-v2')

# ==================== COMMAND INTENT EXTRACTOR ====================

class CommandIntentExtractor:
    """Extract required commands and patterns from examples"""
    
    # Command pattern categories
    COMMAND_CATEGORIES = {
        'static_route': r'^ip route\s+',
        'ospf': r'^router ospf|^network\s+.*area',
        'acl': r'^access-list|^ip access-list',
        'interface_config': r'^interface\s+',
        'vlan': r'^vlan\s+\d+|^name\s+',
        'nat': r'^ip nat',
        'ssh': r'^ip ssh|^crypto key|^ip domain-name',
        'default_gateway': r'^ip default-gateway',
        'dhcp': r'^ip dhcp',
        'bgp': r'^router bgp|^neighbor\s+'
    }
    
    @staticmethod
    def extract_required_commands(examples: List[Dict], requirement: str) -> Dict:
        """Extract commands that are ESSENTIAL for this requirement type"""
        
        command_counter = Counter()
        category_counter = Counter()
        command_patterns = []
        
        # Analyze requirement to determine intent
        req_lower = requirement.lower()
        intent_type = CommandIntentExtractor._detect_intent(req_lower)
        
        for ex in examples:
            for cmd in ex.get('commands', []):
                cmd_lower = cmd.lower()
                
                # Extract base command (first 2-3 words)
                base_parts = cmd_lower.split()[:3]
                base_key = " ".join(base_parts) if len(base_parts) >= 2 else cmd_lower
                command_counter[base_key] += 1
                command_patterns.append(cmd_lower)
                
                # Categorize command
                for cat, pattern in CommandIntentExtractor.COMMAND_CATEGORIES.items():
                    if re.match(pattern, cmd_lower, re.IGNORECASE):
                        category_counter[cat] += 1
        
        # Build required commands list based on intent and frequency
        required_commands = []
        
        # 1. Intent-based mandatory commands
        intent_commands = CommandIntentExtractor._get_intent_commands(intent_type, req_lower)
        required_commands.extend(intent_commands)
        
        # 2. Frequent commands from examples (appear in >= 2 examples)
        for cmd, count in command_counter.most_common(10):
            if count >= 2 and cmd not in required_commands:
                required_commands.append(cmd)
        
        # 3. Category-specific patterns
        dominant_categories = [cat for cat, count in category_counter.most_common(3) if count >= 2]
        
        # Add pattern examples
        pattern_examples = CommandIntentExtractor._get_category_patterns(dominant_categories, command_patterns)
        
        return {
            'required_commands': required_commands[:8],  # Limit to 8 most important
            'pattern_examples': pattern_examples,
            'dominant_categories': dominant_categories,
            'intent_type': intent_type
        }
    
    @staticmethod
    def _detect_intent(requirement: str) -> str:
        """Detect the primary intent of the requirement"""
        if any(x in requirement for x in ['static route', 'static routing', 'default route']):
            return 'static_route'
        elif any(x in requirement for x in ['ospf', 'dynamic routing', 'routing protocol']):
            return 'ospf'
        elif any(x in requirement for x in ['acl', 'access-list', 'access list', 'permit', 'deny', 'block', 'allow']):
            return 'acl'
        elif any(x in requirement for x in ['vlan', 'switch', 'trunk', 'access port']):
            return 'vlan'
        elif any(x in requirement for x in ['nat', 'network address translation', 'port forwarding']):
            return 'nat'
        elif any(x in requirement for x in ['ssh', 'secure shell', 'remote access']):
            return 'ssh'
        elif any(x in requirement for x in ['interface', 'gigabitethernet', 'fastethernet']):
            return 'interface'
        return 'general'
    
    @staticmethod
    def _get_intent_commands(intent: str, requirement: str) -> List[str]:
        """Get mandatory commands for specific intent"""
        commands = []
        
        if intent == 'static_route':
            # Extract IPs from requirement if present
            ip_pattern = r'(\d+\.\d+\.\d+\.\d+)/?(\d+)?'
            ips = re.findall(ip_pattern, requirement)
            if len(ips) >= 2:
                commands.append(f"ip route {ips[0][0]} {ips[1][0]}")  # Pattern
            else:
                commands.append("ip route <network> <mask> <next-hop>")
        
        elif intent == 'ospf':
            commands.append("router ospf <process-id>")
            commands.append("network <network> <wildcard> area <id>")
        
        elif intent == 'acl':
            commands.append("access-list <number> permit/deny <protocol> <source> <dest>")
            commands.append("interface <interface>")
            commands.append("ip access-group <acl-number> in/out")
        
        elif intent == 'vlan':
            commands.append("vlan <id>")
            commands.append("name <description>")
            commands.append("interface vlan<id>")
            commands.append("ip address <ip> <mask>")
            commands.append("no shutdown")
        
        elif intent == 'nat':
            commands.append("ip nat inside source list <acl> interface <interface> overload")
            commands.append("ip nat inside")
            commands.append("ip nat outside")
        
        elif intent == 'ssh':
            commands.append("ip domain-name <domain>")
            commands.append("crypto key generate rsa modulus 2048")
            commands.append("ip ssh version 2")
            commands.append("line vty 0 4")
            commands.append("transport input ssh")
        
        elif intent == 'interface':
            commands.append("interface <interface>")
            commands.append("ip address <ip> <mask>")
            commands.append("no shutdown")
        
        return commands
    
    @staticmethod
    def _get_category_patterns(categories: List[str], command_patterns: List[str]) -> str:
        """Get example patterns for dominant categories"""
        patterns = []
        
        for cat in categories[:3]:
            if cat == 'static_route' and command_patterns:
                # Find a good static route example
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

# ==================== ENHANCED VALIDATOR ====================

class CiscoSyntaxValidator:
    """Enhanced validator with command coverage checking"""
    
    COMMAND_PATTERNS = {
        'ip route': r'^ip route\s+\d+\.\d+\.\d+\.\d+\s+\d+\.\d+\.\d+\.\d+\s+\d+\.\d+\.\d+\.\d+(\s+\d+)?$',
        'router ospf': r'^router ospf\s+\d+$',
        'network': r'^network\s+\d+\.\d+\.\d+\.\d+\s+\d+\.\d+\.\d+\.\d+\s+area\s+\d+$',
        'access-list': r'^access-list\s+\d+\s+(permit|deny)\s+(ip|tcp|udp|icmp)(\s+.*)?$',
        'interface': r'^interface\s+(GigabitEthernet|FastEthernet|Serial|Vlan|Loopback)\d+(/\d+)*(\.\d+)?$',
        'ip address': r'^ip address\s+\d+\.\d+\.\d+\.\d+\s+\d+\.\d+\.\d+\.\d+$',
        'no shutdown': r'^no shutdown$',
        'vlan': r'^vlan\s+\d+$',
        'name': r'^name\s+.+$',
        'ip nat': r'^ip nat (inside|outside|source)',
        'ip ssh': r'^ip ssh',
        'crypto key': r'^crypto key generate rsa'
    }
    
    @staticmethod
    def validate_and_score(config_text: str) -> Tuple[bool, float, List[str], Dict]:
        """Enhanced validation with command tracking"""
        lines = CiscoSyntaxValidator._extract_commands(config_text)
        if not lines:
            return False, 0.0, ["Empty configuration"], {}
        
        valid_count = 0
        issues = []
        commands_found = {}
        
        for line in lines:
            if line.startswith('!') or line.startswith('#'):
                valid_count += 1
                continue
                
            is_valid = False
            for pattern_name, pattern in CiscoSyntaxValidator.COMMAND_PATTERNS.items():
                if re.match(pattern, line, re.IGNORECASE):
                    is_valid = True
                    valid_count += 1
                    commands_found[pattern_name] = commands_found.get(pattern_name, 0) + 1
                    break
            
            if not is_valid and line.strip():
                issues.append(f"Invalid syntax: {line}")
        
        score = valid_count / len(lines) if lines else 0
        is_valid = score >= 0.85
        
        return is_valid, score, issues, commands_found
    
    @staticmethod
    def _extract_commands(config_text: str) -> List[str]:
        """Extract actual commands from formatted config"""
        lines = []
        in_config = False
        
        for line in config_text.split('\n'):
            line = line.strip()
            if not line:
                continue
            if line.startswith('~~~'):
                in_config = not in_config
                continue
            if in_config and not any(line.startswith(x) for x in ['Device', 'Router', 'Switch', 'Firewall']):
                lines.append(line)
        
        return lines
    
    @staticmethod
    def check_required_commands_present(config: str, required_cmds: List[str]) -> List[str]:
        """Check which required commands are missing"""
        config_lower = config.lower()
        missing = []
        
        for req_cmd in required_cmds:
            # Check for base command pattern
            cmd_parts = req_cmd.split()
            if len(cmd_parts) >= 2:
                base_pattern = " ".join(cmd_parts[:2])
                if base_pattern not in config_lower:
                    missing.append(req_cmd)
        
        return missing

# ==================== CONSTRAINT EXTRACTOR ====================

class ConstraintExtractor:
    """Extract strict constraints from validated examples"""
    
    @staticmethod
    def extract_constraints(examples: List[Dict], intent_type: str) -> str:
        """Extract specific constraints based on intent"""
        constraints = []
        
        # Intent-specific constraints
        if intent_type == 'static_route':
            constraints.extend([
                "STATIC ROUTE SYNTAX: ip route <destination-network> <subnet-mask> <next-hop-ip>",
                "Example: ip route 10.1.0.0 255.255.0.0 192.168.1.254",
                "The mask MUST be in dotted decimal format (255.255.0.0, not /16)",
                "Next-hop MUST be a valid IP address in the same subnet"
            ])
        
        elif intent_type == 'ospf':
            constraints.extend([
                "OSPF REQUIRED: router ospf <process-id>",
                "OSPF REQUIRED: network <network> <wildcard> area <area-id>",
                "Process ID can be any number from 1-65535",
                "Wildcard mask is the inverse of subnet mask"
            ])
        
        elif intent_type == 'acl':
            constraints.extend([
                "ACL FORMAT: access-list <number> permit/deny <protocol> <source> <dest>",
                "Standard ACLs: 1-99, Extended ACLs: 100-199 or 2000-2699",
                "Protocol MUST be specified (tcp/udp/icmp/ip)",
                "Port numbers MUST use 'eq <port>' format"
            ])
        
        elif intent_type == 'vlan':
            constraints.extend([
                "VLAN REQUIRED: vlan <id>",
                "VLAN REQUIRED: name <description>",
                "SVI REQUIRED: interface vlan<id>",
                "SVI REQUIRED: ip address <ip> <mask>",
                "SVI REQUIRED: no shutdown"
            ])
        
        elif intent_type == 'interface':
            constraints.extend([
                "INTERFACE REQUIRED: interface <type><number>",
                "INTERFACE REQUIRED: ip address <ip> <mask>",
                "INTERFACE REQUIRED: no shutdown",
                "Interface types: GigabitEthernet, FastEthernet, Serial, Vlan, Loopback"
            ])
        
        # Add universal constraints
        constraints.extend([
            "NO natural language or explanations in output",
            "EVERY command must be valid Cisco IOS syntax",
            "Commands must be in correct order (interface config before IP, ACL before application)"
        ])
        
        return "\n".join([f"• {c}" for c in constraints])

# ==================== RAG SYSTEM ====================

class RAGConstraintSystem:
    """RAG system that provides execution guidance, not just examples"""
    
    def __init__(self, dataset_path: str):
        print("Initializing RAG constraint system with command intent extraction...")
        
        self.formatter = ConfigFormatter()
        self.validator = CiscoSyntaxValidator()
        self.constraint_extractor = ConstraintExtractor()
        self.intent_extractor = CommandIntentExtractor()
        
        # Load and filter high-quality knowledge base
        self._load_and_filter_dataset(dataset_path)
        
        # Create vector database
        self._create_vector_database()
        
        print(f"✓ RAG system ready with {len(self.knowledge_df)} high-quality examples")
    
    def _load_and_filter_dataset(self, dataset_path: str):
        """Load and filter dataset"""
        if not os.path.exists(dataset_path):
            print(f"⚠ Dataset {dataset_path} not found, using fallback mode")
            self.knowledge_df = pd.DataFrame(columns=['requirement', 'configuration', 'quality_score', 'commands'])
            return
        
        try:
            # Try different encodings
            for encoding in ['utf-8', 'latin-1', 'iso-8859-1']:
                try:
                    self.knowledge_df = pd.read_csv(dataset_path, sep=None, engine='python', encoding=encoding)
                    break
                except:
                    continue
            
            self.knowledge_df.columns = self.knowledge_df.columns.str.strip()
            print(f"Loaded {len(self.knowledge_df)} raw examples")
            print(f"Columns: {self.knowledge_df.columns.tolist()}")
            
            # Check required columns
            if 'requirement' not in self.knowledge_df.columns:
                print("ERROR: Dataset missing 'requirement' column")
                sys.exit(1)
            
            if 'configuration' not in self.knowledge_df.columns:
                print("ERROR: Dataset missing 'configuration' column")
                sys.exit(1)
            
            # Score and filter
            scores = []
            for idx, row in self.knowledge_df.iterrows():
                config = str(row.get('configuration', ''))
                _, score, _, _ = self.validator.validate_and_score(config)
                scores.append(score)
            
            self.knowledge_df['quality_score'] = scores
            self.knowledge_df = self.knowledge_df[self.knowledge_df['quality_score'] >= 0.3]
            print(f"Kept {len(self.knowledge_df)} valid examples")
            
            # Normalize configurations
            self._normalize_configurations()
            
        except Exception as e:
            print(f"Error loading dataset: {e}")
            self.knowledge_df = pd.DataFrame(columns=['requirement', 'configuration', 'quality_score', 'commands'])
    
    def _normalize_configurations(self):
        """Normalize configurations"""
        normalized_configs = []
        extracted_commands = []
        
        for idx, row in self.knowledge_df.iterrows():
            config = str(row.get('configuration', ''))
            clean_config = self.formatter.clean_config_text(config)
            device, commands = self.formatter.extract_device_and_commands(clean_config)
            
            normalized_configs.append(self.formatter.format_config(device, commands))
            extracted_commands.append(commands)
        
        self.knowledge_df['normalized_config'] = normalized_configs
        self.knowledge_df['commands'] = extracted_commands
    
    def _create_vector_database(self):
        """Create FAISS vector database"""
        if len(self.knowledge_df) == 0:
            self.index = None
            return
        
        self.knowledge_df['requirement'] = self.knowledge_df['requirement'].fillna('')
        self.knowledge_df['retrieval_text'] = self.knowledge_df.apply(
            lambda row: f"Requirement: {row['requirement']}\nGoal: {row.get('goal', '')}",
            axis=1
        )
        
        texts = self.knowledge_df['retrieval_text'].tolist()
        self.embeddings = EMBEDDING_MODEL.encode(texts, show_progress_bar=True, batch_size=32)
        
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(self.embeddings.astype('float32'))
        
        print(f"✓ Created vector database with {len(self.embeddings)} embeddings")
    
    def retrieve_guidance(self, query: str, k: int = TOP_K) -> Dict:
        """Retrieve execution guidance for the requirement"""
        if self.index is None or len(self.knowledge_df) == 0:
            # Return default guidance
            intent = CommandIntentExtractor._detect_intent(query.lower())
            return {
                'required_commands': CommandIntentExtractor._get_intent_commands(intent, query),
                'constraints': self.constraint_extractor.extract_constraints([], intent),
                'pattern_examples': "",
                'intent_type': intent,
                'dominant_categories': [intent]
            }
        
        # Retrieve similar examples
        enhanced_query = f"Requirement: {query}"
        query_embedding = EMBEDDING_MODEL.encode([enhanced_query])
        
        k_candidates = min(k * 2, len(self.knowledge_df))
        distances, indices = self.index.search(query_embedding.astype('float32'), k_candidates)
        
        # Build candidates
        candidates = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.knowledge_df):
                row = self.knowledge_df.iloc[idx]
                dist = distances[0][i]
                similarity_score = max(0, 1 - (dist / 2))
                
                candidates.append({
                    'requirement': row.get('requirement', ''),
                    'commands': row.get('commands', []),
                    'quality_score': row.get('quality_score', 0.5),
                    'similarity_score': similarity_score
                })
        
        # Sort by quality
        candidates.sort(key=lambda x: (x['quality_score'] * 0.6 + x['similarity_score'] * 0.4), reverse=True)
        top_candidates = candidates[:k]
        
        # Extract execution guidance
        intent_guidance = self.intent_extractor.extract_required_commands(top_candidates, query)
        constraints = self.constraint_extractor.extract_constraints(top_candidates, intent_guidance['intent_type'])
        
        return {
            'required_commands': intent_guidance['required_commands'],
            'constraints': constraints,
            'pattern_examples': intent_guidance['pattern_examples'],
            'intent_type': intent_guidance['intent_type'],
            'dominant_categories': intent_guidance['dominant_categories']
        }

# ==================== CONFIG FORMATTER ====================

class ConfigFormatter:
    """Helper class to format configurations"""
    
    def extract_device_and_commands(self, config_text: str) -> Tuple[str, List[str]]:
        """Extract device name and commands"""
        if pd.isna(config_text) or not config_text:
            return "Router", []
        
        config_str = str(config_text)
        
        # Pattern: Device\n~~~\ncommands\n~~~
        pattern = r'([A-Za-z0-9_-]+)\s*\n~~~\s*\n(.*?)\n~~~'
        match = re.search(pattern, config_str, re.DOTALL)
        if match:
            device = match.group(1).strip()
            commands = [cmd.strip() for cmd in match.group(2).strip().split('\n') if cmd.strip()]
            return device, commands
        
        # Fallback: just commands
        lines = config_str.strip().split('\n')
        commands = [line.strip() for line in lines if line.strip() and not line.strip().startswith('!')]
        return "Router", commands
    
    def clean_config_text(self, config_text: str) -> str:
        """Remove explanations"""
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
        """Format configuration"""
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

# ==================== SELF-CORRECTOR ====================

class SelfCorrector:
    """Self-correction with command coverage validation"""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.validator = CiscoSyntaxValidator()
    
    def correct_with_tracking(self, config: str, required_cmds: List[str], max_iter: int = 3) -> Tuple[str, int, float, List[str]]:
        """Correct config and track improvements"""
        current_config = config
        best_config = config
        best_score = 0.0
        iterations = 0
        
        for iteration in range(max_iter):
            is_valid, score, issues, commands_found = self.validator.validate_and_score(current_config)
            missing = self.validator.check_required_commands_present(current_config, required_cmds)
            
            if score > best_score:
                best_score = score
                best_config = current_config
            
            if score >= 0.95 and not missing:
                iterations = iteration + 1
                return current_config, iterations, score, missing
            
            if not issues and not missing:
                break
            
            if iteration == max_iter - 1:
                iterations = iteration + 1
                break
            
            print(f"     Iteration {iteration + 1}: score {score:.1%}, missing {len(missing)} required commands")
            
            # Generate fix with missing commands emphasis
            fix_prompt = f"""Fix this Cisco IOS configuration.

MISSING REQUIRED COMMANDS:
{chr(10).join([f"- {cmd}" for cmd in missing[:5]]) if missing else "None"}

SYNTAX ERRORS:
{chr(10).join(issues[:5])}

CONFIGURATION:
{current_config}

Return ONLY the corrected configuration with ALL required commands included.
Format: DeviceName
~~~
<corrected commands>
~~~"""
            
            try:
                response = ollama.chat(
                    model=self.model_name,
                    messages=[{'role': 'user', 'content': fix_prompt}],
                    options={'temperature': 0.0, 'num_predict': 2048}
                )
                current_config = response['message']['content'].strip()
                time.sleep(0.3)
                iterations += 1
                
            except Exception as e:
                print(f"     ⚠ Correction failed: {e}")
                break
        
        # Final check for missing commands
        final_missing = self.validator.check_required_commands_present(best_config, required_cmds)
        return best_config, iterations, best_score, final_missing

# ==================== PROMPTS ====================

def get_execution_prompt(requirement: str, guidance: Dict) -> str:
    """Prompt with execution guidance (what commands MUST appear)"""
    
    required_text = ""
    if guidance['required_commands']:
        required_text = "MANDATORY COMMANDS (MUST BE IN CONFIGURATION):\n"
        for cmd in guidance['required_commands']:
            required_text += f"✓ {cmd}\n"
    
    constraints_text = f"\nSYNTAX RULES:\n{guidance['constraints']}\n"
    
    pattern_text = ""
    if guidance['pattern_examples']:
        pattern_text = f"\nREFERENCE PATTERNS:\n{guidance['pattern_examples']}\n"
    
    return f"""You are a senior Cisco IOS engineer.

REQUIREMENT:
{requirement}

{required_text}

{constraints_text}

{pattern_text}

EXECUTION RULES:
1. Include EVERY command from the MANDATORY list
2. Use correct syntax from SYNTAX RULES
3. Order commands logically (interfaces first, then routing, then ACLs)
4. NO explanations or comments

OUTPUT FORMAT:
DeviceName
~~~
<ALL mandatory commands + any additional needed commands>
~~~

Generate the complete configuration now:"""

# ==================== MAIN PROCESSING ====================

def call_zephyr_model(prompt: str, temperature: float = 0.1) -> str:
    """Call Zephyr model"""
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

def validate_and_fix_format(config_text: str, formatter: ConfigFormatter) -> str:
    """Ensure config follows format"""
    if not config_text or config_text.startswith('Error:'):
        return "Router\n~~~\n! Configuration generation failed\n~~~"
    
    device, commands = formatter.extract_device_and_commands(config_text)
    valid_commands = [cmd for cmd in commands if cmd and len(cmd) > 2 and not cmd.startswith('!')]
    
    if not valid_commands:
        valid_commands = ["! No valid commands generated"]
    
    return formatter.format_config(device, valid_commands)

def process_requirement(requirement: str, rag_system: RAGConstraintSystem, 
                       formatter: ConfigFormatter, corrector: SelfCorrector) -> Dict:
    """Process requirement with execution guidance"""
    
    results = {
        'Requirement': requirement,
        'Intent Type': '',
        'Required Commands': '',
        'LLM Config Agent': 'RAG-Execution-V4',
        'LLM Configuration Answer': '',
        'Missing Commands': '',
        'Final Quality Score': 0,
        'Total Time': 0
    }
    
    total_start = time.time()
    
    print(f"\n{'='*80}")
    print(f"PROCESSING: {requirement[:100]}...")
    print('='*80)
    
    # Step 1: Get execution guidance
    print("\n1. Extracting execution guidance...")
    start = time.time()
    guidance = rag_system.retrieve_guidance(requirement)
    print(f"   ✓ Intent: {guidance['intent_type']}")
    print(f"   ✓ Required commands: {len(guidance['required_commands'])}")
    print(f"   ✓ Time: {round(time.time() - start, 2)}s")
    
    results['Intent Type'] = guidance['intent_type']
    results['Required Commands'] = "; ".join(guidance['required_commands'][:5])
    
    # Step 2: Generate with execution guidance
    print("\n2. Generating configuration...")
    start = time.time()
    
    prompt = get_execution_prompt(requirement, guidance)
    configuration = call_zephyr_model(prompt, temperature=0.1)
    configuration = validate_and_fix_format(configuration, formatter)
    
    gen_time = round(time.time() - start, 2)
    print(f"   ✓ Generated in {gen_time}s")
    
    # Step 3: Self-correction with command validation
    print("\n3. Validating and correcting...")
    start = time.time()
    
    corrected, iterations, score, missing = corrector.correct_with_tracking(
        configuration, guidance['required_commands']
    )
    
    results['LLM Configuration Answer'] = corrected
    results['Missing Commands'] = "; ".join(missing[:3]) if missing else "None"
    results['Final Quality Score'] = score
    
    print(f"   ✓ Corrected after {iterations} iterations")
    print(f"   ✓ Quality score: {score:.1%}")
    print(f"   ✓ Missing commands: {len(missing)}")
    
    results['Total Time'] = round(time.time() - total_start, 2)
    
    # Preview
    print("\n   Configuration Preview:")
    for line in corrected.split('\n')[:7]:
        print(f"     {line}")
    
    return results

# ==================== DATASET FUNCTIONS ====================

def combine_datasets(directory: str) -> pd.DataFrame:
    """Combine CSV files from directory"""
    combined = pd.DataFrame()
    
    if not os.path.exists(directory):
        return combined
    
    for file in glob.glob(os.path.join(directory, "*.csv")):
        try:
            for sep in [',', '\t', ';']:
                try:
                    data = pd.read_csv(file, sep=sep, encoding='utf-8')
                    combined = pd.concat([combined, data], ignore_index=True)
                    print(f"✓ Loaded {file}")
                    break
                except:
                    continue
        except Exception as e:
            print(f"Error reading {file}: {e}")
    
    return combined

def append_to_csv(filename: str, row_data: Dict) -> None:
    """Append results to CSV"""
    file_exists = os.path.isfile(filename)
    df = pd.DataFrame([row_data])
    df.to_csv(filename, mode='a', header=not file_exists, index=False)

def get_last_processed() -> int:
    """Get checkpoint"""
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
    print("\n" + "="*80)
    print("EXECUTION-GUIDED RAG CISCO CONFIGURATION GENERATOR")
    print("v4 - Command Intent + Mandatory Commands + Self-Correction")
    print("="*80)
    
    # Initialize
    print("\nInitializing RAG system...")
    rag_system = RAGConstraintSystem(RAG_DATASET)
    formatter = ConfigFormatter()
    corrector = SelfCorrector(MODEL_NAME)
    
    # Load requirements
    print(f"\nLoading requirements from '{REQUIREMENTS_DIR}'...")
    if not os.path.exists(REQUIREMENTS_DIR):
        print(f"❌ Directory '{REQUIREMENTS_DIR}' not found!")
        sys.exit(1)
    
    requirements_df = combine_datasets(REQUIREMENTS_DIR)
    
    if requirements_df.empty:
        print(f"❌ No requirements found!")
        sys.exit(1)
    
    # Find requirement column
    req_col = None
    for col in requirements_df.columns:
        if 'requirement' in col.lower() or 'text' in col.lower():
            req_col = col
            break
    
    if not req_col:
        req_col = requirements_df.columns[0]
    
    print(f"✓ Loaded {len(requirements_df)} requirements")
    
    # Process
    start_row = get_last_processed()
    print(f"\nStarting from row {start_row + 1}")
    
    for idx in range(start_row, len(requirements_df)):
        req = str(requirements_df.iloc[idx][req_col]).strip()
        if not req or req.lower() in ['nan', 'null']:
            save_checkpoint(idx)
            continue
        
        print(f"\n\n[{idx + 1}/{len(requirements_df)}]")
        
        try:
            results = process_requirement(req, rag_system, formatter, corrector)
            append_to_csv(RESULTS_FILE, results)
            save_checkpoint(idx)
            time.sleep(0.5)
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
            save_checkpoint(idx)
    
    print("\n" + "="*80)
    print("COMPLETE!")
    print(f"Results: {RESULTS_FILE}")
    print("="*80)